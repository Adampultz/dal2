use crate::config::Config;
use crate::spectrum::Analysis;
/// The weighted terms of the latest spectral loss, which add up to it.
#[derive(Debug, Clone, Copy, Default)]
pub struct LossParts {
    pub wasserstein: f32,
    pub level: f32,
    pub mssl: f32,
}

pub struct SpectralLoss {
    last_parts: LossParts,
    pub ms_fft_target: Vec<Analysis>,
    pub ms_fft_agent: Vec<Analysis>,
    pub log_mags_instrument: Vec<f32>,
    normalize_log_mags: bool,
    eps: f32,
    cutoff_bin: usize,
    mag_scale_id: usize,
    config: Config,
}

impl SpectralLoss {
    pub fn new(config: &Config) -> Self {
        let ms_fft_target = config
            .fft
            .fft_scales
            .iter()
            .map(|&size| Analysis::new(size, &config.fft))
            .collect();
        let ms_fft_agent = config
            .fft
            .fft_scales
            .iter()
            .map(|&size| Analysis::new(size, &config.fft))
            .collect();
        let eps = config.reward.eps;
        let mag_scale_id = config.env.obs_mag_scale_id;
        let cutoff_bin = (
            (config.fft.cutoff_freq * config.fft.fft_scales[mag_scale_id] as f32 / config.audio.sample_rate as f32).ceil() + 2.0_f32) as usize; 
        let log_mags_instrument = vec![0.0_f32; cutoff_bin];
        let normalize_log_mags = config.reward.normalize_log_mags;  

        Self {
            last_parts: LossParts::default(),
            ms_fft_target,
            ms_fft_agent,
            log_mags_instrument,
            eps,
            normalize_log_mags,
            cutoff_bin,
            mag_scale_id,
            config: config.clone(),
        }
    }

    pub fn get_cutoff_bin(&self) -> usize{
        self.cutoff_bin
    }

    pub fn get_magnitudes_instrument(&self) -> &[f32]{
        &self.ms_fft_agent[self.mag_scale_id].get_magnitudes()
    }

    pub fn get_magnitudes_target(&self) -> &[f32]{
        &self.ms_fft_target[self.mag_scale_id].get_magnitudes()
    }

    pub fn get_log_magnitudes_instrument(&mut self) -> &[f32] {
        let magnitudes = &self.ms_fft_agent[self.mag_scale_id].get_magnitudes()[0..self.cutoff_bin];
        for (i, val) in self.log_mags_instrument.iter_mut().enumerate() {
            let log_mag = if self.normalize_log_mags {
                                    ((magnitudes[i] + self.eps).ln() - self.eps.ln()) / -self.eps.ln()
                                } else {
                                    (magnitudes[i] + self.eps).ln()
                                };

            *val = log_mag;
        };
        &self.log_mags_instrument
    }

    pub fn mssl(&mut self, target_audio_chunk: &[f32], agent_audio_chunk: &[f32]) ->f32 {
        let mut loss = 0.0_f32;

        for i in 0..self.ms_fft_agent.len() {
            loss += loss_per_scale(target_audio_chunk, 
                agent_audio_chunk, 
                &mut self.ms_fft_target[i], 
                &mut self.ms_fft_agent[i], 
                self.eps,
                self.config.reward.mssl_normalized)
        };

        loss / self.ms_fft_agent.len() as f32
    }

    pub fn get_loss(&mut self,
    target_audio_chunk: &[f32],
    agent_audio_chunk: &[f32]) -> f32{
        let mssl = if self.config.reward.mssl_weight > 0.0 {
            self.mssl(&target_audio_chunk, &agent_audio_chunk)
        } else {
            self.ms_fft_target[self.mag_scale_id].get_mag_avg_per_chunk(&target_audio_chunk);
            self.ms_fft_agent[self.mag_scale_id].get_mag_avg_per_chunk(&agent_audio_chunk);
            0.0_f32
        };
        let (wasserstein, rms_loss) = wasserstein_octaves(&self.ms_fft_target[self.mag_scale_id].get_magnitudes()[1..self.cutoff_bin], 
        &self.ms_fft_agent[self.mag_scale_id].get_magnitudes()[1..self.cutoff_bin], 
        self.eps);

        self.last_parts = LossParts {
            wasserstein: wasserstein * self.config.reward.wasserstein_weight,
            level: rms_loss * self.config.reward.rms_weight,
            mssl: mssl * self.config.reward.mssl_weight,
        };
        -(self.last_parts.wasserstein + self.last_parts.level + self.last_parts.mssl)
    }

    pub fn last_parts(&self) -> LossParts {
        self.last_parts
    }
}

    pub fn wasserstein_octaves(magnitudes_a: &[f32], magnitudes_b: &[f32], eps: f32) -> (f32, f32) {
    let mut mag_sum_a = 0.0_f32;
    let mut mag_sum_b = 0.0_f32;
    let mut mag_sum_a_squared = 0.0_f32;
    let mut mag_sum_b_squared = 0.0_f32;
    let mut a_running_share = 0.0_f32;
    let mut b_running_share = 0.0_f32;
    let mut w_o = 0.0_f32;
    for i in 0..magnitudes_a.len() {
        mag_sum_a += magnitudes_a[i];
        mag_sum_b += magnitudes_b[i];
        mag_sum_a_squared += magnitudes_a[i].powf(2.0);
        mag_sum_b_squared += magnitudes_b[i].powf(2.0);
    };
    let rms_loss = ((mag_sum_b_squared.sqrt() + eps) / (mag_sum_a_squared.sqrt() + eps)).log2().abs();

    mag_sum_a += eps;
    mag_sum_b += eps;

    for i in 0..magnitudes_a.len() {
        a_running_share += magnitudes_a[i] / mag_sum_a;
        b_running_share += magnitudes_b[i] / mag_sum_b;
        w_o += (a_running_share - b_running_share).abs() * ((i + 2) as f32 / (i + 1) as f32).log2();
    };
    (w_o, rms_loss)
}


pub fn loss_per_scale(
    target_audio_chunk: &[f32],
    agent_audio_chunk: &[f32],
    analysis_target: &mut Analysis,
    analysis_agent: &mut Analysis,
    eps: f32,
    normalized: bool,
) -> f32 {
    let target_mags = analysis_target.get_mag_avg_per_chunk(target_audio_chunk);
    let agent_mags = analysis_agent.get_mag_avg_per_chunk(agent_audio_chunk);
    let l2_norm = |mags: &[f32]| mags.iter().map(|m| m * m).sum::<f32>().sqrt();
    let (target_scale, agent_scale) = if normalized {
        (1.0 / (l2_norm(target_mags) + eps), 1.0 / (l2_norm(agent_mags) + eps))
    } else {
        (1.0, 1.0)
    };
    let mut diff = 0.0_f32;
    let mut t_squared = 0.0_f32;
    let mut log = 0.0_f32;

    for (t, a) in target_mags.iter().zip(agent_mags) {
        let (t, a) = (t * target_scale, a * agent_scale);
        diff += (t - a).powf(2.0);
        t_squared += t.powf(2.0);
        log += ((t + eps).ln() - (a + eps).ln()).abs();
    }

    let loss =
        (diff.sqrt() / (t_squared.sqrt() + eps)) + log / analysis_agent.get_num_bins() as f32;

    loss
}



// #[cfg(test)]
// mod tests {
//     use super::*;
//     use std::f32::consts::PI;

//     /// A sine with `cycles` full cycles per 4096 samples. With `cycles` a
//     /// multiple of 8, it falls exactly on an FFT bin at every default scale
//     /// (512 to 4096), so its spectrum is a clean peak with no leakage beyond
//     /// the Hann window's two neighbouring bins.
//     fn sine(len: usize, cycles: usize, amplitude: f32) -> Vec<f32> {
//         (0..len)
//             .map(|n| amplitude * (2.0 * PI * cycles as f32 * n as f32 / 4096.0).sin())
//             .collect()
//     }

//     fn default_mssl() -> (Mssl, usize) {
//         let config = Config::default();
//         let chunk_size = config.fft.audio_chunk_size;
//         (Mssl::new(&config), chunk_size)
//     }

//     #[test]
//     fn identical_signals_give_zero_loss() {
//         let (mut mssl, len) = default_mssl();
//         let audio = sine(len, 64, 0.5);

//         let loss = mssl.mssl(&audio, &audio);

//         assert!(loss.abs() < 1e-4, "expected ~0, got {loss}");
//     }

//     /// Same frequency, agent at half the target's amplitude. Spectral
//     /// convergence is |T - 0.5T| / |T| = 0.5 exactly at every scale; the log
//     /// term only differs in the ~3 peak bins (by ln 2 each), averaged over
//     /// hundreds of bins, so it adds little. Expected total: just above 0.5.
//     #[test]
//     fn half_amplitude_gives_spectral_convergence_of_one_half() {
//         let (mut mssl, len) = default_mssl();
//         let target = sine(len, 64, 0.5);
//         let agent = sine(len, 64, 0.25);

//         let loss = mssl.mssl(&target, &agent);

//         assert!(loss > 0.5 && loss < 0.6, "expected just above 0.5, got {loss}");
//     }

//     /// Equally loud sines whose peaks don't overlap at any scale. Spectral
//     /// convergence is sqrt(|T|^2 + |A|^2) / |T| = sqrt(2) ~ 1.414; the log term
//     /// adds roughly 0.1 (six bins differing by ~10 nats, averaged over the
//     /// bins). Expected total: about 1.5.
//     #[test]
//     fn non_overlapping_frequencies_give_spectral_convergence_of_sqrt_two() {
//         let (mut mssl, len) = default_mssl();
//         let target = sine(len, 64, 0.5);
//         let agent = sine(len, 256, 0.5);

//         let loss = mssl.mssl(&target, &agent);

//         assert!(loss > 1.41 && loss < 1.7, "expected ~1.5, got {loss}");
//     }

//     #[test]
//     fn loss_orders_mismatches_sensibly() {
//         let (mut mssl, len) = default_mssl();
//         let target = sine(len, 64, 0.5);

//         let identical = mssl.mssl(&target, &target);
//         let wrong_amplitude = mssl.mssl(&target, &sine(len, 64, 0.25));
//         let wrong_frequency = mssl.mssl(&target, &sine(len, 256, 0.5));

//         assert!(identical < wrong_amplitude, "{identical} !< {wrong_amplitude}");
//         assert!(wrong_amplitude < wrong_frequency, "{wrong_amplitude} !< {wrong_frequency}");
//     }

//     /// A silent target must not produce NaN or infinity: the eps in spectral
//     /// convergence's denominator keeps the division finite (the value itself
//     /// is huge, which is fine - the target being silent is degenerate).
//     #[test]
//     fn silent_target_gives_finite_loss() {
//         let (mut mssl, len) = default_mssl();
//         let target = vec![0.0_f32; len];
//         let agent = sine(len, 64, 0.5);

//         let loss = mssl.mssl(&target, &agent);

//         assert!(loss.is_finite(), "expected a finite loss, got {loss}");
//     }

//     /// The analyzers are reused across calls; their buffers must not carry
//     /// anything over from one call to the next.
//     #[test]
//     fn repeated_calls_give_the_same_loss() {
//         let (mut mssl, len) = default_mssl();
//         let target = sine(len, 64, 0.5);
//         let agent = sine(len, 256, 0.3);

//         let first = mssl.mssl(&target, &agent);
//         let second = mssl.mssl(&target, &agent);

//         assert_eq!(first, second);
//     }
// }

#[cfg(test)]
mod normalized_tests {
    use super::*;
    use std::f32::consts::TAU;

    fn tone(frequency: f32, amplitude: f32) -> Vec<f32> {
        (0..8192).map(|n| amplitude * (TAU * frequency * n as f32 / 48000.0).sin()).collect()
    }

    fn loss(target: &[f32], agent: &[f32], normalized: bool) -> f32 {
        let config = Config::default();
        let mut analysis_target = Analysis::new(4096, &config.fft);
        let mut analysis_agent = Analysis::new(4096, &config.fft);
        loss_per_scale(target, agent, &mut analysis_target, &mut analysis_agent, config.reward.eps, normalized)
    }

    #[test]
    fn normalized_loss_ignores_the_overall_level() {
        let target = tone(440.0, 0.5);
        let quiet = tone(440.0, 0.5 * 0.0158); // 36 dB down
        assert!(loss(&target, &quiet, true) < 0.05, "{}", loss(&target, &quiet, true));
        assert!(loss(&target, &quiet, false) > 0.9, "{}", loss(&target, &quiet, false));
    }

    #[test]
    fn normalized_loss_still_sees_the_shape_of_the_spectrum() {
        let target = tone(440.0, 0.5);
        let same_shape = tone(440.0, 0.1);
        let other_pitch = tone(1100.0, 0.1);
        assert!(loss(&target, &other_pitch, true) > loss(&target, &same_shape, true) + 0.5);
    }

    #[test]
    fn without_normalizing_the_loss_is_what_it_was() {
        // Spectral convergence of half the amplitude is 0.5, plus a small log term
        let loss = loss(&tone(440.0, 0.5), &tone(440.0, 0.25), false);
        assert!(loss > 0.5 && loss < 0.6, "{loss}");
    }
}
