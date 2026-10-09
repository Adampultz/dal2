# PPO for Oscillator-Bank Spectral Matching — Design

## Goal

Train a PPO agent (continuous action space) to drive a bank of sine oscillators in
SuperCollider so that the resulting audio's spectrum approximates a fixed target
spectrum. Later extension: add curiosity-driven exploration (intrinsic reward from
a forward-dynamics model's prediction error) on top of the same environment.

## System architecture

Two processes, two channels between them:

```text
 ┌─────────────────────────┐        OSC (control, via rosc/UDP)        ┌──────────────────────┐
 │   Rust (dal2)            │ ───────────────────────────────────────► │   SuperCollider       │
 │                          │   set oscillator k: freq, amp             │   (scsynth)           │
 │  PPO agent (candle)      │                                            │   K-oscillator        │
 │  Env / step loop         │                                            │   SynthDef, renders   │
 │                          │ ◄─────────────────────────────────────── │   audio continuously  │
 │  FFT (rustfft)           │   audio samples, via loopback device      │   to loopback output  │
 │  Audio capture (cpal)    │   (BlackHole loopback), NOT via OSC       │                        │
 └─────────────────────────┘                                            └──────────────────────┘
```

- **Control channel (OSC / rosc):** Rust → SC only. Each step, Rust sends new
  `(freq, amp)` for each of the K oscillators.
- **Audio channel (cpal):** SC → Rust only. Rust captures audio from a loopback
  device that SC's output is routed to. OSC is not used for audio — UDP/OSC
  messages aren't a reasonable transport for raw sample streams.
- FFT and spectral-distance computation happen entirely in Rust, on the captured
  audio.

Resolved: loopback device is BlackHole (macOS) — see Audio capture contract
below for detail. Still assumes it's installed/configured before this is
testable end-to-end (environment-level setup, not a code task).

## Environment spec

### Action space

Continuous, per-oscillator **relative** `(freq_pct_change, amp_pct_change)`,
for K oscillators → vector of size `2K`. K is a config value (currently
**8**), swept across separate runs rather than fixed — network and SynthDef
sizing both derive from it. The policy does not output absolute freq/amp; it
outputs a multiplicative delta applied to each oscillator's current freq/amp:

```text
new_freq = current_freq * (1 + freq_pct_change)
new_amp  = current_amp  * (1 + amp_pct_change)
```

The environment holds each oscillator's current `(freq, amp)` as internal
state (needed as the base the percentage is applied to) — this state is never
exposed to the policy (see Observation space below).

- Policy outputs are unbounded (Gaussian mean + log-std, standard PPO continuous
  setup); squashed/rescaled into a small percentage-change range before
  applying — small on purpose, to avoid the agent overshooting past a good
  tuning. The policy still learns *where within* that small range to act
  (i.e. the range is a ceiling, not a fixed step size); the exact ceiling is a
  hyperparameter to be tuned empirically rather than derived analytically.
- Clamping: hard clamp `new_freq`/`new_amp` to configured bounds after applying
  the percentage change (e.g. freq clamped to something in the neighborhood of
  `20 Hz`–`8000 Hz`, amp to its own range) — both bounds are hyperparameters,
  not hardcoded constants, so they can be swept/tuned rather than fixed at
  design time.
- K itself is resolved above (swept, currently 8) — see the paragraph
  introducing this section.

### Observation space

Magnitude spectrum only (from the FFT of the current captured audio chunk),
computed in Rust via `rustfft`. The policy does **not** observe current
oscillator `(freq, amp)` state — it only ever sees the resulting spectrum, and
infers/adjusts implicitly through how the spectrum responds to its actions.
This still behaves close to Markov despite not exposing oscillator state
directly, since the spectrum is (approximately) a deterministic function of
that state.

- **Resolved:** log-magnitude, floored (`ln(magnitude + eps)`) to avoid `-inf`
  on near-zero bins — same `eps` and normalized-magnitude convention as the
  reward's log-magnitude term below (see Reward section for the full
  eps/normalization approach).
- Target spectrum itself does not need to be part of the observation while it's
  fixed (per current plan) — reward already encodes it. If/when the target
  becomes randomized per episode, it will need to join the observation.

### Reward

Negative **multi-scale spectral loss** between current spectrum and target
spectrum: spectral distance computed at several FFT sizes spanning 512 to
4096 samples, then summed/averaged across scales. Small windows contribute
better time resolution, large windows contribute better frequency resolution
— this is the standard multi-resolution STFT loss approach used in
neural-audio-synthesis work (DDSP, Parallel WaveGAN, etc.).

Note this is a separate FFT computation from the one feeding the
observation (above) — the observation spectrum is single-scale, computed for
the policy's own input each step; the reward's multi-scale loss is computed
independently for the reward signal. `fft.rs` needs to support both an
arbitrary single requested size (observation) and a fixed set of sizes
(reward).

- **Resolved:** scale set = `{512, 1024, 2048, 4096}` (four scales, powers of
  two).
- **Resolved:** per-scale distance = spectral convergence (linear magnitude,
  `‖S_target − S_pred‖_F / ‖S_target‖_F`, scale-invariant by construction) plus
  an L1 loss on log-magnitude (`mean(|ln(S_target + eps) − ln(S_pred + eps)|)`),
  summed. The log term needs the epsilon floor — `S_pred` comes from a
  K-oscillator bank and will stay sparse (near-zero between oscillator peaks)
  even when the target is full-spectrum acoustic audio, regardless of how rich
  the target itself is.
- **Resolved — eps/normalization convention:** `fft.rs` normalizes raw FFT
  output (e.g. divide by `N`) so magnitude scale is comparable across all four
  scales and the observation spectrum, rather than raw/unnormalized (which
  would scale ~proportional to N and make one `eps` behave inconsistently
  across scales). Spectral convergence's denominator (`‖S_target‖_F`) also
  gets the same `+ eps` floor, to avoid division by zero on a silent
  scale/frame. `eps` itself is one shared hyperparameter (config.rs, small
  starting guess e.g. `1e-5`, tuned empirically), used identically for the
  observation's log floor, the reward's log floor, and the spectral
  convergence denominator floor.
- **Resolved implication:** the captured audio chunk per step (N ms) must be
  long enough to contain at least one full window at the largest scale (4096
  samples) — e.g. ~93 ms at 44.1kHz, ~85 ms at 48kHz. This sets a lower bound
  on chunk length N, so N can no longer be chosen independently of the
  reward's FFT sizes (see Step semantics below).

### Step semantics

One step:

1. Rust sends `(freq, amp)` per oscillator to SC over OSC.
2. **Settle wait:** Rust waits `glide_ms` (+ a small margin — OSC delivery,
   SC's control-block quantization, and audio pipeline delay before the ramp
   even starts) before capturing anything. The oscillators are smoothed in
   the SynthDef (e.g. `Lag.kr`) to simulate a string being tuned, so the
   audio genuinely hasn't reached the new state until this ramp completes —
   capturing before that would mix pre-action and in-transition audio into
   the reward for this step, corrupting credit assignment.
3. Rust captures N ms of *settled* audio via cpal from the loopback device.
4. Rust computes FFT → magnitude spectrum → reward (distance to fixed target).

Two hyperparameters here, both in config.rs:

- `glide_ms` — the SynthDef's smoothing/ramp time (the "string tuning" glide),
  and simultaneously the settle wait Rust uses before capturing. These need to
  stay in sync between the SynthDef and the Rust-side config — worth deciding
  whether `glide_ms` is sent to SC as a controllable SynthDef arg (single
  source of truth) or duplicated as a constant in both places (simpler, but a
  drift risk if one changes without the other).
- `N` — capture length, currently **1000 ms** (comfortably above the ~93 ms
  lower bound the reward's 4096-sample scale imposes, see above).

Total wall-clock time per step is `glide_ms + N`, not just `N` — worth keeping
in mind since it further extends the per-episode wall-clock cost noted below.

### Episode semantics

- Fixed number of steps per episode: hyperparameter, currently **1024**. Note
  this is a real-time environment (each step captures live audio, no
  fast-forwarding), so at the current 1000 ms step length, one episode costs
  ~17 minutes of wall-clock time — worth using a much shorter horizon during
  initial pipeline debugging, then raising it once the loop is verified
  working end-to-end.
- `reset()`: re-randomizes both oscillator frequencies and amplitudes (fresh
  random `freq` and fresh random `amp` per oscillator, independently). Target
  spectrum stays fixed across resets, for now.
- Later: once this works, target spectrum randomization per episode is a likely
  next step (would require adding target to the observation, per above).

### Curiosity extension (later, not now)

Forward-dynamics model `f(obs, action) → predicted next_obs`, trained
alongside the policy; intrinsic reward = prediction error
`‖next_obs − f(obs, action)‖`. Combined reward = extrinsic (spectral distance)
plus β times intrinsic, or intrinsic-only depending on the experiment.

This doesn't change today's environment design — the reason to note it now is
that the env interface should expose clean `(obs, action, next_obs, reward)`
transitions from the start, so bolting on a curiosity module later doesn't
require restructuring `step()`.

## OSC message contract (Rust → SC)

Note: the SynthDef / `.scd` implementation itself is out of scope for this
doc — that's being written independently. This section only covers the
interface Rust depends on.

**Resolved:** a single SynthDef containing all K oscillators, with `(freq,
amp)` smoothed (e.g. `Lag.kr`, ramp time `glide_ms`) per oscillator to
simulate a string being tuned. Since it's one synth node, "set all K at once"
is a single `/n_set` message with `2K` args, rather than K separate messages
to K synth instances.

## Audio capture contract (SC → Rust, via cpal)

- Loopback device: BlackHole (macOS). SC's output bus routes to the BlackHole
  input; cpal opens BlackHole's output as its capture device.
- Sample rate and buffer size cpal opens the stream with.
- **Resolved:** synchronization is a fixed settle wait of `glide_ms` (+ small
  margin) after sending OSC, before capture starts — see Step semantics above.
  Grounded in a real, known quantity (the SynthDef's own glide time) rather
  than an arbitrarily calibrated buffer.

## Module layout (structure only — no logic yet)

```text
src/
  main.rs              wiring: build env, build agent, run training loop
  config.rs             hyperparameter struct + loader, deserialized from a
                         TOML file (all tunables: K, freq/amp ranges, pct-change
                         ceiling, N, glide_ms, episode horizon, reward scale
                         set, eps, ...)

  env/
    mod.rs               Env trait (reset/step, generic over obs/action types)
    oscillator_env.rs     concrete SC-backed environment implementing Env

  osc/
    mod.rs               thin rosc-based client: connect, send oscillator params

  audio/
    mod.rs               cpal-based loopback capture: open stream, pull N-ms chunks

  fft.rs                 rustfft wrapper: windowing, N-normalized magnitude,
                         floored log-magnitude (shared eps)

  nn/
    mod.rs
    policy.rs            candle-based Gaussian policy network
    value.rs             candle-based value network

  ppo/
    mod.rs
    rollout_buffer.rs     stores trajectories, computes GAE
    trainer.rs            clipped surrogate objective, optimization loop

  logger.rs              structured training-metrics logger (serde_json,
                         JSONL) — config record once at run start, then one
                         record per episode/update (reward, losses, entropy,
                         ...). Same pattern as acoustic_niche's GenerationLogger.

  curiosity/              (added later)
    forward_model.rs
```

`nn.rs` (currently empty, single file) would become the `nn/` module above.

## Dependencies (Cargo.toml additions, not yet applied)

| Crate | Purpose |
| --- | --- |
| `rosc` | OSC encode/decode for the control channel |
| `cpal` | audio input stream from the loopback device |
| `rustfft` | FFT for spectrum computation |
| `candle-core`, `candle-nn` | tensors/autodiff for policy + value nets |
| `rand`, `rand_distr` | action sampling from Gaussian policy, env randomization |
| `serde`, `toml` | hyperparameter config file loading (all tunables live in one TOML file, not hardcoded) |
| `serde_json` | structured training-metrics logging (JSONL), same pattern as `acoustic_niche`'s `GenerationLogger` |
| `anyhow` or `thiserror` | error handling across OSC/audio/FFT boundaries |
| `tracing` | diagnostic instrumentation (leveled, timestamped) — distinct from the `serde_json` metrics logger: for watching runtime/timing behavior live (e.g. verifying the `glide_ms` settle wait actually holds up in practice), not for recording experiment results |

## Open questions to resolve before scaffolding

1. ~~Loopback device setup~~ — resolved: BlackHole.
2. ~~Observation contents~~ — resolved: spectrum only, no oscillator state,
   log-magnitude (floored).
3. ~~Percentage-change range / clamping~~ — resolved in shape: small range
   (ceiling is a tunable hyperparameter, not fixed), hard-clamped to
   configurable freq (~20–8000 Hz neighborhood) and amp bounds, both exposed
   as hyperparameters rather than hardcoded. Exact numeric values still need
   empirical tuning once training is running.
4. ~~Reward metric~~ — resolved: multi-scale spectral loss (spectral
   convergence + floored log-magnitude L1 per scale, summed), FFT sizes
   `{512, 1024, 2048, 4096}`.
5. ~~Chunk length N~~ — resolved: hyperparameter, currently 1000 ms.
6. ~~Episode horizon~~ — resolved: hyperparameter, currently 1024 steps
   (~17 min wall-clock/episode at current step length — consider a shorter
   value during initial pipeline debugging).
7. ~~All hyperparameters~~ — resolved: single TOML config file, loaded via
   `serde`/`toml` into a `config.rs` struct, rather than hardcoded constants.
8. ~~Amp reset behavior~~ — resolved: randomized on `reset()`, same as freq.
9. ~~SynthDef shape~~ — resolved: single SynthDef, K oscillators, smoothed
   params (`Lag.kr`, `glide_ms`).
10. ~~OSC-to-audio sync~~ — resolved: fixed settle wait = `glide_ms` + margin.
11. ~~K (oscillator count)~~ — resolved: swept, not fixed. `K` is a config
    value (currently **8**), not hardcoded — the policy/value network
    dimensionality (`2K` action dims) is sized off it, so separate runs at
    different K can be compared without touching code.
12. ~~`eps`/normalization convention~~ — resolved: `fft.rs` normalizes raw FFT
    output (divide by `N`) so magnitude scale is comparable across all scales;
    one shared `eps` hyperparameter (small starting guess, e.g. `1e-5`) floors
    the observation's log-magnitude, the reward's log-magnitude L1 term, and
    the spectral convergence denominator, identically everywhere.
13. ~~`glide_ms` single source of truth~~ — out of scope for this doc: the
    SynthDef/`.scd` implementation is being written independently. Rust's
    `glide_ms` config value just needs to match whatever the SynthDef actually
    uses.
