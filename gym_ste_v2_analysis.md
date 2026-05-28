# gym_ste_v2 분석 메모

클론 위치: `/home/shin/research/diff_est/gym_ste_v2`

## 전체 구조

- `gym_ste_v2/envs/common/ste_pf_base.py`: 공통 Gym 환경, gas plume/measurement 모델, particle 초기화, 공통 step/reset/render.
- `gym_ste_v2/envs/common/particle_filter.py`: source `(x, y, q)`에 대한 particle filter 핵심 구현.
- `gym_ste_v2/envs/pf_conv/*`: 전체 particle 배열을 관측으로 내보내는 convergence 환경.
- `gym_ste_v2/envs/pf_conv_cent/*`: particle weighted mean/covariance만 관측으로 내보내는 compact 환경.
- `gym_ste_v2/envs/pf_gmm_conv/*`: particle cloud를 3-component GMM summary로 압축.
- `gym_ste_v2/envs/pf_gmm6_conv/*`: GMM component를 6개로 확장.
- `gym_ste_v2/envs/pf_cent_gmm_conv/*`: 3-component GMM summary + global PF center/covariance.
- `gym_ste_v2/envs/pf_infotaxis/*`: normalization 없이 환경/PF 파라미터까지 관측에 포함하는 infotaxis용 변형.

## Source/환경 생성 방식

기본 랜덤 source 모델은 각 `extreme.py`의 `_set_init_state()`에서 생성한다.

- agent: `x ~ U(0, court_lx)`, `y ~ U(0, court_ly)`
- source 위치: `goal_x ~ U(0.2*court_lx, 0.8*court_lx)`, `goal_y ~ U(0.2*court_ly, 0.8*court_ly)`
- source strength: `gas_q ~ U(1000, 3000)`
- diffusivity: `gas_d ~ U(5, 15)`
- lifetime: `gas_t ~ U(500, 1500)`
- wind direction: `wind_mean_phi ~ U(0, 360)` degree
- wind speed: `wind_mean_speed ~ U(0, 4)`

`*_extreme_mat.py` 계열은 `random_states_rate.mat`의 `[0, 1]` rate 값을 같은 범위로 스케일링한다.

- `agent_x_rate*court_lx`, `agent_y_rate*court_ly`
- `goal_x_rate*court_lx`, `goal_y_rate*court_ly`
- `5 + gas_d_rate*10`
- `500 + gas_t_rate*1000`
- `1000 + gas_q_rate*2000`
- `wind_mean_phi_rate*360`
- `wind_mean_speed_rate*4`

주의: `*_extreme_mat.py`에는 `/root/gym_ste_v2/.../random_states_rate.mat` 절대경로가 박혀 있어서 그대로는 현재 경로에서 깨진다.

## Gas plume 및 measurement 모델

True concentration은 `StePFilterBaseEnv._gas_conc()`에 있다.

```text
dist = sqrt((goal_x - x)^2 + (goal_y - y)^2)
y_n = -(x - goal_x)*sin(phi) + (y - goal_y)*cos(phi)
lambda = sqrt(gas_d * gas_t / (1 + wind_speed^2 * gas_t / (4*gas_d)))
conc = gas_q/(4*pi*gas_d*dist) * exp(-y_n*wind_speed/(2*gas_d) - dist/lambda) - conc_eps
conc = max(conc, 0)
```

Measurement는 true concentration에 환경 노이즈와 센서 노이즈를 순서대로 더한다.

- 현재 활성 구현은 `env_sig=0.1`, `sensor_sig_m=0.05`를 함수 내부 상수로 사용한다.
- class field에는 `env_sig=0.2`, `sensor_sig_m=0.1`이 있고 particle filter likelihood는 이 field 값을 쓴다.
- 즉 true measurement generation과 PF likelihood의 noise scale이 서로 다르다. 의도인지 버그인지 확인 필요.

## Particle filter

상태는 source 후보 `(pf_x, pf_y, pf_q)`이고 기본 particle 수는 `pf_num=2000`.

초기화:

- `pf_x ~ U(0, court_lx)`
- `pf_y ~ U(0, court_ly)`
- `pf_q ~ U(0, max_q)`, `max_q=5000`
- weights는 균등분포.

업데이트 흐름:

1. 현재 agent 위치에서 측정값 `gas_measure`와 wind sensor 값 `(wind_d, wind_s)`를 얻는다.
2. 각 particle source 후보로 예상 concentration을 계산한다.
3. Gaussian likelihood로 `gauss_new`를 계산한다.
4. 기존 weight에 likelihood를 곱하고 normalize한다.
5. effective sample size `1/sum(w^2)`가 `0.5*pf_num`보다 작거나 likelihood가 모두 같으면 resampling한다.
6. resampling 뒤 Gaussian jitter proposal을 만들고 Metropolis accept/reject로 particle을 조금 이동시킨다.
7. resampling 뒤 weight는 다시 균등분포로 초기화한다.

PF predicted concentration은 true plume 식과 거의 같지만 `- conc_eps` 보정과 `max(conc,0)` clipping이 없다. 이 차이도 재사용 시 맞출지 결정해야 한다.

## GMM summary

`pf_gmm_conv`와 `pf_gmm6_conv`는 PF resampling 직후(`particle_filter.update_count == 0`)에만 particle `(x, y)` cloud를 `GaussianMixture`로 fit한다.

- `pf_gmm_conv`: 3 components
- `pf_gmm6_conv`: 6 components
- `pf_cent_gmm_conv`: 3 components + global weighted mean/covariance

각 component별 출력은 `(weighted mean_x, weighted mean_y, var_x, var_y, sklearn mixture weight)` 형태다. Component 내부 평균은 PF weights를 다시 normalize해서 계산하지만 covariance는 단순 unweighted variance다.

## 재사용 시 체크리스트

- `.mat` 기반 초기화가 필요하면 절대경로를 package-relative path로 바꿔야 한다.
- 현재 Python 환경에는 `gym`, `scipy`, `sklearn`이 없어 실행 검증은 못 했다.
- `setup.py`가 `packages=['gym_ste_v2']`만 지정해서 wheel/normal install 시 subpackage 누락 가능성이 있다. `find_packages()`로 바꾸는 게 안전하다.
- Gym 0.18 시대 코드라 최신 Gymnasium API와 `step/reset` 반환 형식이 다르다.
- `temp/` 파일과 일부 infotaxis/hard 파일은 `gym_ste` 구 패키지명을 import하거나 entry point가 잘못되어 있어 기준 구현으로 쓰지 않는 편이 좋다.
- PF likelihood 식의 Gaussian prefactor가 `1/(sqrt(2*pi)*sigma^2)`로 되어 있다. 일반적인 1D normal density는 `1/(sqrt(2*pi)*sigma)`라서 의도 확인이 필요하다.
