# Pretrain 핵심 하이퍼파라미터

`scripts/train.py`가 `configs/default.yaml`로부터 실제 로드하며, 학습 동역학·수렴·일반화에 직접 영향을 주어 탐색 가치가 있는 항목만 정리한다. 데이터 골격 상수(`total_joints` 등), 모델 식별자(`clip_model` 등), 환경 변수(`device`, `save_dir` 등), 추론 전용(`cfg_scale`), 로깅용(`log_every`, `num_t_buckets`)은 제외했다.

코드 참조는 모두 사전학습 경로 기준이다.

---

## 1. 옵티마이저 & 스케줄

[scripts/train.py:218-236](scripts/train.py#L218-L236)

| 키 | 현재값 | 역할 | 권장 탐색 범위 |
|---|---|---|---|
| `pretrain.learning_rate` | `1.0e-4` | AdamW peak LR. 워밍업·코사인 스케줄의 정점 | `3e-5 ~ 3e-4` (로그 스케일) |
| `pretrain.weight_decay` | `1.0e-4` | AdamW L2 정규화 | `0 ~ 1e-2` |
| `pretrain.warmup_epochs` | `5` | 선형 워밍업 길이 ([train.py:326-330](scripts/train.py#L326-L330)) | `num_epochs`의 5~10% |
| `pretrain.grad_clip` | `1.0` | `clip_grad_norm_` 임계 | `0.5 ~ 5.0` |
| `pretrain.ema_decay` | `0.9999` | EMA 모델 업데이트율. 검증·체크포인트는 EMA 사용 | `0.999 ~ 0.9999` |
| `pretrain.lr_eta_min` | `1.0e-6` | CosineAnnealingLR 최저 LR | `1e-7 ~ 1e-5` |

**주의:** 현재 `num_epochs=1`과 `warmup_epochs=5`가 모순(워밍업 종료 전에 학습이 끝남). 본 학습 실행 전 `num_epochs`를 정상화해야 한다.

---

## 2. 배치 & 시퀀스

[scripts/train.py:140-156](scripts/train.py#L140-L156)

| 키 | 현재값 | 역할 | 비고 |
|---|---|---|---|
| `pretrain.batch_size` | `4` | DataLoader 배치 크기 | GPU 메모리 한계가 1차 제약 |
| `pretrain.accumulation_steps` | `1` | gradient accumulation | effective batch = `batch_size × accumulation_steps`. batch_size를 늘리지 못할 때 보강 |
| `pretrain.max_frames` | `200` | 시퀀스 truncation/padding 길이 | 메모리 vs 문맥 길이 trade-off |
| `pretrain.num_epochs` | `1` | 전체 epoch 수 | 현재 값은 디버그 수준 |

`prefetch_factor`도 YAML에서 받지만 throughput 영향이라 품질 HP가 아니다 — `num_workers > 0`일 때만 사용된다.

---

## 3. Diffusion

[scripts/train.py:190-198](scripts/train.py#L190-L198), [models/diffusion.py](models/diffusion.py)

| 키 | 현재값 | 역할 | 권장 |
|---|---|---|---|
| `model.diffusion.num_timesteps` | `1000` | DDPM 스텝 수 | `500 / 1000 / 2000` 비교 |
| `model.diffusion.beta_schedule` | `"cosine"` | `cosine`/`linear` 분기 ([diffusion.py:53-56](models/diffusion.py#L53-L56)) | `cosine` vs `linear` |
| `model.diffusion.cfg_dropout` | `0.1` | 학습 시 condition drop 확률 ([diffusion.py:222-225](models/diffusion.py#L222-L225)) | `0.1 ~ 0.2` |
| `model.diffusion.pred_x0_clamp` | `5.0` | 예측 x0 대칭 클램프 ([diffusion.py:152-153](models/diffusion.py#L152-L153)) | 정규화 통계에 맞춰 조정 (`None`/`3`/`5`/`10`) |
| `model.diffusion.cosine_s` | `0.008` | cosine β 스케줄 offset ([diffusion.py:12-19](models/diffusion.py#L12-L19)) | `0.001 ~ 0.02` |

---

## 4. 모델 Capacity — Transformer

[scripts/train.py:177-181](scripts/train.py#L177-L181)

| 키 | 현재값 | 역할 |
|---|---|---|
| `model.transformer.d_model` | `512` | 모델 hidden dim. `text_encoder.text_dim`과 일치시킴 |
| `model.transformer.nhead` | `8` | 멀티헤드 attention 헤드 수 (`d_model % nhead == 0` 제약) |
| `model.transformer.num_decoder_layers` | `6` | decoder 블록 수 |
| `model.transformer.dim_feedforward` | `2048` | FFN 내부 차원 |
| `model.transformer.dropout` | `0.1` | dropout 비율 |

`d_model`은 `text_dim`과 한 묶음으로 변경해야 한다. 재학습 비용이 크므로 다른 HP를 잡은 뒤 후순위로 탐색.

---

## 5. GNN & Decoder

[scripts/train.py:184-187](scripts/train.py#L184-L187)

| 키 | 현재값 | 역할 |
|---|---|---|
| `model.gnn.hidden_dim` | `256` | 그래프 어텐션 hidden |
| `model.gnn.num_layers` | `2` | GNN 레이어 수 |
| `model.decoder.head_dim` | `256` | 파트별 디코더 head 차원 |

---

## 6. 텍스트 인코더 Freeze 정책

[scripts/train.py:168-174](scripts/train.py#L168-L174)

| 키 | 현재값 | 역할 |
|---|---|---|
| `model.text_encoder.freeze_clip` | `true` | CLIP 미세조정 여부 |
| `model.text_encoder.freeze_xlmr` | `false` | XLM-R 미세조정 여부. 현재 학습됨 — 큰 영향 |
| `model.text_encoder.text_dim` | `512` | 텍스트 출력 차원 (`transformer.d_model`과 정합 필요) |

freeze 조합 `(true/true)`, `(true/false)`, `(false/true)`, `(false/false)` 4가지 비교가 의미 있다.

---

## 7. 손실 가중치

[scripts/train.py:199-208](scripts/train.py#L199-L208), [utils/losses.py](utils/losses.py)

| 키 | 현재값 | 역할 |
|---|---|---|
| `training.loss.reconstruction` | `1.0` | L1 재구성 |
| `training.loss.velocity` | `0.5` | 시간적 smoothness |
| `training.loss.bone_length` | `0.2` | 뼈 길이 일관성 |
| `training.loss.position` | `1.0` | 3D 좌표(앞 3채널) 직접 매칭 |
| `training.loss.hand_weight` | `2.0` | 양손 파트 손실 배율 ([losses.py:131-132](utils/losses.py#L131-L132)) |
| `training.loss.face_weight` | `1.5` | 얼굴 파트 손실 배율 ([losses.py:133](utils/losses.py#L133)) |

수어 모션에서 손·얼굴은 핵심 의미 채널이므로 `hand_weight`/`face_weight`가 가장 큰 lever다.

---

## 우선순위 가이드

탐색 비용 대비 영향이 큰 순서로:

1. **`learning_rate`, `batch_size × accumulation_steps`, `num_epochs`** — 학습 동역학의 척추
2. **손실 가중치 6개** (`reconstruction`, `velocity`, `bone_length`, `position`, `hand_weight`, `face_weight`) — 어느 신체 부위·어느 제약을 우선시할지 결정
3. **`freeze_xlmr`, `ema_decay`, `grad_clip`, `weight_decay`, `lr_eta_min`** — 안정성·일반화
4. **`d_model`, `num_decoder_layers`, `dim_feedforward`, `dropout`** — 모델 용량 (재학습 비용 큼)
5. **`cfg_dropout`, `num_timesteps`, `beta_schedule`, `cosine_s`, `pred_x0_clamp`** — diffusion 세부

## 탐색 시 체크리스트

- `num_epochs ≥ warmup_epochs` 확인 (현재 1 vs 5 모순)
- `d_model == text_dim` 정합
- `data.total_joints == sum(model.decoder.*_joints)` ([train.py:663-670](scripts/train.py#L663-L670)에 assertion)
- `d_model % nhead == 0`
- `pred_x0_clamp` 변경 시 전처리 정규화 통계와 정합성 검증
