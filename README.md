# Digital Communication Systems · IEEE 802.16e LDPC

GIST EC5204 Digital Communication Systems 과제를 Python으로 구현한 프로젝트입니다. 과제 안내서 `docs/Project Description-2026.pdf`를 바탕으로, 288비트 정보 블록을 576비트 코드워드로 부호화하고 BPSK로 변조해 AWGN 채널에서 전송합니다. 수신 측에서는 sum-product 알고리즘으로 LDPC를 복호하고, 같은 $E_b/N_0$에서 부호화하지 않은 BPSK와 비교합니다.

## 실행 준비

프로젝트 루트에서 가상환경을 만들고 의존성을 설치합니다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Mission 1 · 비트 오류율과 부호화 이득

무작위 비트를 전송하고 $E_b/N_0$ 지점마다 비트 오류 1,000개를 목표로 모아 비트 오류율(BER)을 계산합니다. LDPC 시뮬레이션을 비부호화 BPSK의 시뮬레이션 및 이론 곡선과 비교합니다. 아래 결과에서 BER $10^{-5}$ 기준 부호화 이득은 약 6.8 dB입니다.

```bash
python mission1_ber.py
```

전체 실행에 약 10분이 걸리며, `results/mission1_ber.csv`와 `figures/mission1_ber.png`를 저장합니다. CSV가 있으면 `python mission1_ber.py --plot`으로 그래프만 다시 그릴 수 있습니다.

![Mission 1의 BER 곡선과 부호화 이득](figures/mission1_ber.png)

## Mission 2 · 이미지 전송과 복원

이미지를 비트로 변환해 전송한 뒤, 0 dB와 3 dB에서 각각 원본, 비부호화 수신 영상, LDPC 복호 영상을 비교합니다. 아래 예제에서는 3 dB에서 LDPC 복호 후 비트 오류가 관측되지 않았습니다.

```bash
python mission2_image.py                   # 기본 이미지 사용
python mission2_image.py path/to/photo.jpg # 원하는 이미지로 실행
```

기본 입력은 `data/origin_img.jpg`입니다. 실행에는 약 15초가 걸리며, 결과는 `figures/mission2_images.png`에 저장됩니다.

![0 dB와 3 dB에서 원본, 비부호화 수신 영상, LDPC 복호 영상 비교](figures/mission2_images.png)
