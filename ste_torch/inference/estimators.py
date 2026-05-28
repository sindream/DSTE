from __future__ import annotations

import torch

from ..core.gas import GasModelConfig, gas_concentration, measurement_log_prob


class ObservationHistory:
    def __init__(self) -> None:
        self.xy: list[torch.Tensor] = []
        self.measurement: list[torch.Tensor] = []
        self.wind_phi: list[torch.Tensor] = []
        self.wind_speed: list[torch.Tensor] = []

    def append(self, xy: torch.Tensor, measurement: torch.Tensor, wind_phi: torch.Tensor, wind_speed: torch.Tensor) -> None:
        self.xy.append(xy)
        self.measurement.append(measurement)
        self.wind_phi.append(wind_phi)
        self.wind_speed.append(wind_speed)

    def tensors(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.cat(self.xy, dim=1),
            torch.cat(self.measurement, dim=1),
            torch.cat(self.wind_phi, dim=1),
            torch.cat(self.wind_speed, dim=1),
        )


class _BaseEstimator:
    def __init__(
        self,
        num_envs: int,
        num_particles: int,
        gas_d: torch.Tensor,
        gas_t: torch.Tensor,
        *,
        config: GasModelConfig,
        seed: int = 1,
        gym_compat: bool = True,
    ) -> None:
        self.num_envs = int(num_envs)
        self.num_particles = int(num_particles)
        self.gas_d = gas_d
        self.gas_t = gas_t
        self.config = config
        self.gym_compat = bool(gym_compat)
        self.device = gas_d.device
        self.dtype = gas_d.dtype
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(seed)
        self.low = torch.tensor([0.0, 0.0, 0.0], device=self.device, dtype=self.dtype)
        self.high = torch.tensor(
            [config.court_lx, config.court_ly, 5000.0],
            device=self.device,
            dtype=self.dtype,
        )

    def rand(self, *shape: int) -> torch.Tensor:
        return torch.rand(*shape, device=self.device, dtype=self.dtype, generator=self.generator)

    def randn(self, *shape: int) -> torch.Tensor:
        return torch.randn(*shape, device=self.device, dtype=self.dtype, generator=self.generator)

    def _predict_particles(
        self,
        particles: torch.Tensor,
        xy: torch.Tensor,
        wind_phi: torch.Tensor,
        wind_speed: torch.Tensor,
    ) -> torch.Tensor:
        return gas_concentration(
            xy[:, :, None, :],
            particles[:, None, :, :2],
            particles[:, None, :, 2],
            self.gas_d[:, None, None],
            self.gas_t[:, None, None],
            wind_phi[:, :, None],
            wind_speed[:, :, None],
            conc_eps=0.0 if self.gym_compat else self.config.conc_eps,
            clip=False if self.gym_compat else True,
        )

    def _log_likelihood(
        self,
        particles: torch.Tensor,
        xy: torch.Tensor,
        measurement: torch.Tensor,
        wind_phi: torch.Tensor,
        wind_speed: torch.Tensor,
    ) -> torch.Tensor:
        pred = self._predict_particles(particles, xy, wind_phi, wind_speed)
        logp = measurement_log_prob(
            measurement[:, :, None],
            pred,
            env_sig=self.config.env_sig,
            sensor_sig_m=self.config.sensor_sig_m,
            min_sigma=self.config.min_sigma,
            sigma_power=2.0 if self.gym_compat else 1.0,
        )
        return logp.sum(dim=1)


class TorchParticleFilter(_BaseEstimator):
    def __init__(
        self,
        num_envs: int,
        num_particles: int,
        gas_d: torch.Tensor,
        gas_t: torch.Tensor,
        *,
        config: GasModelConfig,
        seed: int = 1,
        gym_compat: bool = True,
        resample_fraction: float = 0.5,
        jitter_scale: float = 0.15,
    ) -> None:
        super().__init__(num_envs, num_particles, gas_d, gas_t, config=config, seed=seed, gym_compat=gym_compat)
        self.resample_fraction = float(resample_fraction)
        self.jitter_scale = float(jitter_scale)
        unit = self.rand(num_envs, num_particles, 3)
        self.particles = self.low + unit * (self.high - self.low)
        self.log_weights = torch.full(
            (num_envs, num_particles),
            -torch.log(torch.as_tensor(float(num_particles), device=self.device, dtype=self.dtype)),
            device=self.device,
            dtype=self.dtype,
        )

    @torch.no_grad()
    def estimate(self) -> torch.Tensor:
        weights = torch.softmax(self.log_weights, dim=1)
        return (weights[:, :, None] * self.particles).sum(dim=1)

    @torch.no_grad()
    def estimate_mean(self) -> torch.Tensor:
        return self.particles.mean(dim=1)

    @torch.no_grad()
    def estimate_map(self) -> torch.Tensor:
        idx = torch.argmax(self.log_weights, dim=1)
        return self.particles[torch.arange(self.num_envs, device=self.device), idx]

    @torch.no_grad()
    def effective_sample_size(self) -> torch.Tensor:
        weights = torch.softmax(self.log_weights, dim=1)
        return 1.0 / weights.square().sum(dim=1).clamp_min(1e-12)

    @torch.no_grad()
    def update(self, xy: torch.Tensor, measurement: torch.Tensor, wind_phi: torch.Tensor, wind_speed: torch.Tensor) -> None:
        log_likelihood = self._log_likelihood(self.particles, xy, measurement, wind_phi, wind_speed)
        self.log_weights = self.log_weights + log_likelihood
        self.log_weights = self.log_weights - torch.logsumexp(self.log_weights, dim=1, keepdim=True)
        needs_resample = self.effective_sample_size() < self.num_particles * self.resample_fraction
        if needs_resample.any():
            self._resample_and_rejuvenate(needs_resample, xy, measurement, wind_phi, wind_speed, log_likelihood)

    @torch.no_grad()
    def _resample_and_rejuvenate(
        self,
        mask: torch.Tensor,
        xy: torch.Tensor,
        measurement: torch.Tensor,
        wind_phi: torch.Tensor,
        wind_speed: torch.Tensor,
        current_log_likelihood: torch.Tensor,
    ) -> None:
        weights = torch.softmax(self.log_weights, dim=1)
        cdf = torch.cumsum(weights, dim=1)
        cdf[:, -1] = 1.0
        u0 = self.rand(self.num_envs, 1) / self.num_particles
        positions = u0 + torch.arange(self.num_particles, device=self.device, dtype=self.dtype)[None, :] / self.num_particles
        idx = torch.searchsorted(cdf.contiguous(), positions.contiguous(), right=False).clamp_max(self.num_particles - 1)
        resampled = torch.gather(self.particles, 1, idx[:, :, None].expand(-1, -1, 3))
        resampled_loglik = torch.gather(current_log_likelihood, 1, idx)

        std = resampled.std(dim=1, keepdim=True).clamp_min(1e-3)
        proposal = resampled + self.jitter_scale * std * self.randn(*resampled.shape)
        proposal = proposal.clamp(self.low, self.high)
        proposal_loglik = self._log_likelihood(proposal, xy, measurement, wind_phi, wind_speed)
        accept = torch.log(self.rand(self.num_envs, self.num_particles).clamp_min(1e-12)) < (proposal_loglik - resampled_loglik)
        rejuvenated = torch.where(accept[:, :, None], proposal, resampled)

        self.particles = torch.where(mask[:, None, None], rejuvenated, self.particles)
        uniform = -torch.log(torch.as_tensor(float(self.num_particles), device=self.device, dtype=self.dtype))
        self.log_weights = torch.where(mask[:, None], torch.full_like(self.log_weights, uniform), self.log_weights)


class TorchSVGD(_BaseEstimator):
    def __init__(
        self,
        num_envs: int,
        num_particles: int,
        gas_d: torch.Tensor,
        gas_t: torch.Tensor,
        *,
        config: GasModelConfig,
        seed: int = 2,
        gym_compat: bool = True,
        lr: float = 0.03,
        bandwidth_scale: float = 1.0,
        average_log_likelihood: bool = True,
        adam: bool = True,
        analytic_q: bool = True,
    ) -> None:
        super().__init__(num_envs, num_particles, gas_d, gas_t, config=config, seed=seed, gym_compat=gym_compat)
        self.lr = float(lr)
        self.bandwidth_scale = float(bandwidth_scale)
        self.average_log_likelihood = bool(average_log_likelihood)
        self.adam = bool(adam)
        self.analytic_q = bool(analytic_q)
        self.transport_dims = 2 if self.analytic_q else 3
        z0 = self.rand(num_envs, num_particles, self.transport_dims).clamp(1e-4, 1.0 - 1e-4)
        self.u = torch.logit(z0)
        self._adam_m = torch.zeros_like(self.u)
        self._adam_v = torch.zeros_like(self.u)
        self._adam_t = 0
        self.history = ObservationHistory()

    def particles(self) -> torch.Tensor:
        z = torch.sigmoid(self.u)
        particles = self.low[: self.transport_dims] + z * (self.high[: self.transport_dims] - self.low[: self.transport_dims])
        if self.transport_dims == 2:
            q = torch.ones(*particles.shape[:2], 1, device=self.device, dtype=self.dtype)
            q = q * (0.5 * (self.low[2] + self.high[2]))
            particles = torch.cat([particles, q], dim=-1)
        return particles

    def _least_squares_q(
        self,
        particles: torch.Tensor,
        xy: torch.Tensor,
        measurement: torch.Tensor,
        wind_phi: torch.Tensor,
        wind_speed: torch.Tensor,
    ) -> torch.Tensor:
        unit = gas_concentration(
            xy[:, :, None, :],
            particles[:, None, :, :2],
            torch.ones_like(particles[:, None, :, 2]),
            self.gas_d[:, None, None],
            self.gas_t[:, None, None],
            wind_phi[:, :, None],
            wind_speed[:, :, None],
            conc_eps=0.0,
            clip=False,
        )
        target = measurement[:, :, None]
        if not self.gym_compat:
            target = target + self.config.conc_eps
        numerator = (unit * target).sum(dim=1)
        denominator = unit.square().sum(dim=1).clamp_min(1e-8)
        return (numerator / denominator).clamp(self.low[2], self.high[2])

    def _with_analytic_q(
        self,
        particles: torch.Tensor,
        xy: torch.Tensor,
        measurement: torch.Tensor,
        wind_phi: torch.Tensor,
        wind_speed: torch.Tensor,
    ) -> torch.Tensor:
        if not self.analytic_q:
            return particles
        q = self._least_squares_q(particles, xy, measurement, wind_phi, wind_speed)
        return torch.cat([particles[:, :, :2], q[:, :, None]], dim=-1)

    def _history_particles(self) -> torch.Tensor:
        particles = self.particles()
        if self.history.xy and self.analytic_q:
            hist_xy, hist_measure, hist_phi, hist_speed = self.history.tensors()
            particles = self._with_analytic_q(particles, hist_xy, hist_measure, hist_phi, hist_speed)
        return particles

    def _svgd_log_likelihood(
        self,
        particles: torch.Tensor,
        xy: torch.Tensor,
        measurement: torch.Tensor,
        wind_phi: torch.Tensor,
        wind_speed: torch.Tensor,
    ) -> torch.Tensor:
        particles = self._with_analytic_q(particles, xy, measurement, wind_phi, wind_speed)
        return self._log_likelihood(particles, xy, measurement, wind_phi, wind_speed)

    @torch.no_grad()
    def estimate(self) -> torch.Tensor:
        return self._history_particles().mean(dim=1)

    @torch.no_grad()
    def estimate_map(self) -> torch.Tensor:
        if not self.history.xy:
            return self.estimate()
        hist_xy, hist_measure, hist_phi, hist_speed = self.history.tensors()
        particles = self._history_particles()
        logp = self._log_likelihood(particles, hist_xy, hist_measure, hist_phi, hist_speed)
        idx = torch.argmax(logp, dim=1)
        return particles[torch.arange(self.num_envs, device=self.device), idx]

    @torch.no_grad()
    def estimate_weighted(self) -> torch.Tensor:
        if not self.history.xy:
            return self.estimate()
        hist_xy, hist_measure, hist_phi, hist_speed = self.history.tensors()
        particles = self._history_particles()
        logp = self._log_likelihood(particles, hist_xy, hist_measure, hist_phi, hist_speed)
        weights = torch.softmax(logp, dim=1)
        return (weights[:, :, None] * particles).sum(dim=1)

    def update(
        self,
        xy: torch.Tensor,
        measurement: torch.Tensor,
        wind_phi: torch.Tensor,
        wind_speed: torch.Tensor,
        *,
        iters: int = 5,
    ) -> None:
        self.history.append(xy.detach(), measurement.detach(), wind_phi.detach(), wind_speed.detach())
        hist_xy, hist_measure, hist_phi, hist_speed = self.history.tensors()
        for _ in range(int(iters)):
            self._svgd_step(hist_xy, hist_measure, hist_phi, hist_speed)

    def _svgd_step(self, xy: torch.Tensor, measurement: torch.Tensor, wind_phi: torch.Tensor, wind_speed: torch.Tensor) -> None:
        u = self.u.detach().clone().requires_grad_(True)
        z = torch.sigmoid(u)
        transported = self.low[: self.transport_dims] + z * (
            self.high[: self.transport_dims] - self.low[: self.transport_dims]
        )
        if self.transport_dims == 2:
            q = torch.ones(*transported.shape[:2], 1, device=self.device, dtype=self.dtype)
            q = q * (0.5 * (self.low[2] + self.high[2]))
            particles = torch.cat([transported, q], dim=-1)
        else:
            particles = transported
        logp = self._svgd_log_likelihood(particles, xy, measurement, wind_phi, wind_speed)
        log_jacobian = torch.log(z.clamp_min(1e-8)) + torch.log((1.0 - z).clamp_min(1e-8))
        logp = logp + log_jacobian.sum(dim=-1)
        if self.average_log_likelihood:
            logp = logp / max(1, xy.shape[1])
        grad_logp = torch.autograd.grad(logp.sum(), u)[0]

        diff = u[:, :, None, :] - u[:, None, :, :]
        dist2 = diff.square().sum(dim=-1)
        median = torch.median(dist2.detach().flatten(start_dim=1), dim=1).values
        h = median / torch.log(torch.as_tensor(float(self.num_particles + 1), device=self.device, dtype=self.dtype))
        h = (h * self.bandwidth_scale).clamp_min(1e-4)
        kernel = torch.exp(-dist2 / h[:, None, None])

        k_t = kernel.transpose(1, 2)
        attractive = torch.bmm(k_t, grad_logp) / self.num_particles
        repulsive = (2.0 / h[:, None, None]) * (k_t[:, :, :, None] * diff).sum(dim=2) / self.num_particles
        phi = attractive + repulsive
        if self.adam:
            beta1 = 0.9
            beta2 = 0.999
            self._adam_t += 1
            self._adam_m = beta1 * self._adam_m + (1.0 - beta1) * phi.detach()
            self._adam_v = beta2 * self._adam_v + (1.0 - beta2) * phi.detach().square()
            m_hat = self._adam_m / (1.0 - beta1**self._adam_t)
            v_hat = self._adam_v / (1.0 - beta2**self._adam_t)
            step = self.lr * m_hat / (torch.sqrt(v_hat) + 1e-8)
        else:
            step = self.lr * phi
        self.u = (u + step).detach().clamp(-12.0, 12.0)
