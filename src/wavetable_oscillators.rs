use std::f32::consts::PI;
pub struct SineOscillator {
    frequency: f32,
    wavetable: Vec<f32>,
    wt_resolution: f32,
    wt_index_increment: f32,
    wt_size: usize,
    wt_size_f: f32,
    wt_phase: f32,
}

pub struct SineOscBank {
    oscillator_bank: Vec<SineOscillator>,
    frequencies: Vec<f32>,
    amplitudes: Vec<f32>,
    sample_chunk_mixed: Vec<f32>,
    sample_chunks_ind: Vec<f32>,
    audio_chunk_size: usize,
    num_oscillators: usize,
}

impl SineOscBank {
    pub fn new(
        num_oscillators: usize,
        frequencies: Vec<f32>,
        amplitudes: Vec<f32>,
        wt_size: usize,
        sample_rate: usize,
        audio_chunk_size: usize,
    ) -> Self {
        let oscillator_bank = frequencies
            .iter()
            .map(|f| SineOscillator::new(*f, wt_size, sample_rate))
            .collect();
        let sample_chunk_mixed = vec![0.0_f32; audio_chunk_size];
        let sample_chunks_ind = vec![0.0_f32; num_oscillators * audio_chunk_size];

        Self {
            oscillator_bank,
            frequencies,
            amplitudes,
            sample_chunk_mixed,
            sample_chunks_ind,
            audio_chunk_size,
            num_oscillators,
        }
    }

    pub fn get_sample_chunk(&mut self) -> (&[f32], &[f32]) {
        self.sample_chunk_mixed.fill(0.0);

        // sample_chunks_ind is a flat vector for efficientcy. We index into each oscillator's chunk
        for (i, c) in self.sample_chunks_ind.chunks_mut(self.audio_chunk_size).enumerate() {
            // Iterate over each chunk's samples
            for (t, val) in c.iter_mut().enumerate() {
                let sample = self.oscillator_bank[i].next_sample() * self.amplitudes[i];
                // Add sample to oscillator's chunk in vector
                *val = sample;
                // Accumulate samples into the mixdown chunk
                self.sample_chunk_mixed[t] += sample;
            }
        }

        (&self.sample_chunks_ind, &self.sample_chunk_mixed)
    }

    // One mixed sample of all oscillators, without allocating (safe to call in the audio callback)
    pub fn next_mixed_sample(&mut self) -> f32 {
        let mut sample = 0.0_f32;
        for (i, s) in self.oscillator_bank.iter_mut().enumerate() {
            sample += s.next_sample() * self.amplitudes[i]
        }
        sample
    }

    // One sample per oscillator written into `samples`, returning their mix, without
    // allocating (safe to call in the audio callback)
    pub fn next_samples(&mut self, samples: &mut [f32]) -> f32 {
        let mut mix = 0.0_f32;
        for (i, s) in self.oscillator_bank.iter_mut().enumerate() {
            let sample = s.next_sample() * self.amplitudes[i];
            samples[i] = sample;
            mix += sample;
        }
        mix
    }

    pub fn set_frequencies(&mut self, frequencies: &Vec<f32>) {
        for (i, f) in frequencies.iter().enumerate() {
            let freq = *f;
            self.oscillator_bank[i].set_frequency(freq);
            self.frequencies[i] = freq;
        }
    }

    pub fn set_amplitudes(&mut self, amplitudes: Vec<f32>) {
        self.amplitudes = amplitudes;
    }

    pub fn update_state(&mut self, state: &[f32]) {
        for (i, s) in state.chunks_exact(2).enumerate() {
            let freq = s[0];
            self.oscillator_bank[i].set_frequency(freq);
            self.frequencies[i] = freq;
            self.amplitudes[i] = s[1];
        } 
    }

    pub fn get_frequencies(&self) -> &[f32]{
        &self.frequencies
    }

    pub fn get_amplitudes(&self) -> &[f32]{
        &self.amplitudes
    }

}

impl SineOscillator {
    pub fn new(frequency: f32, wt_size: usize, sample_rate: usize) -> Self {
        let mut wavetable = vec![0.0; wt_size];
        let wt_resolution = wt_size as f32 / sample_rate as f32;

        for i in 0..wt_size {
            let phase = PI * 2.0 * i as f32 / wt_size as f32;
            wavetable[i] = phase.sin();
        }

        Self {
            frequency: frequency,
            wavetable: wavetable,
            wt_resolution: wt_resolution,
            wt_index_increment: frequency * wt_resolution,
            wt_size: wt_size,
            wt_size_f: wt_size as f32,
            wt_phase: 0.0,
        }
    }

    pub fn set_frequency(&mut self, frequency: f32) {
        self.frequency = frequency;
        self.wt_index_increment = frequency * self.wt_resolution;
    }


    pub fn next_sample(&mut self) -> f32 {
        let frac = self.wt_phase.fract(); // Fractional part for interpolation
        let index = (self.wt_phase as usize) % self.wt_size;
        let next_index = (index + 1) % self.wt_size;
        let sample = self.wavetable[index] * (1.0 - frac) + self.wavetable[next_index] * frac;

        self.wt_phase += self.wt_index_increment;
        while self.wt_phase >= self.wt_size_f {
            self.wt_phase -= self.wt_size_f
        }

        while self.wt_phase < 0.0 {
            self.wt_phase += self.wt_size_f
        }

        sample
    }

    pub fn reset_phase(&mut self, value: f32) {
        self.wt_phase = value;
    }
}

// #[cfg(test)]
// mod tests {
//     use super::*;
//     use crate::config::FftConfig;
//     use crate::spectrum::Analysis;

//     const SAMPLE_RATE: usize = 48_000;
//     const FFT_SIZE: usize = 4096;
//     const CHUNK: usize = 8192;
//     /// Measured: from 1024 entries up, the interpolation error sits at the
//     /// float rounding floor (~1.8e-8); 512 entries reach ~4.7e-6, close to eps.
//     const WT_SIZE: usize = 4096;
//     const TOLERANCE: f32 = 1e-3;
//     /// Bins away from any peak must stay well below the loss's eps (1e-5).
//     const FLOOR: f32 = 1e-6;

//     /// Frequency in Hz that falls exactly on FFT bin `bin` at FFT_SIZE.
//     fn bin_freq(bin: usize) -> f32 {
//         bin as f32 * SAMPLE_RATE as f32 / FFT_SIZE as f32
//     }

//     fn analysis() -> Analysis {
//         let config = FftConfig {
//             fft_scales: vec![FFT_SIZE],
//             audio_chunk_size: CHUNK,
//             hop_size_divisor: 4,
//             cutoff_freq: 8000.0,
//         };
//         Analysis::new(FFT_SIZE, &config)
//     }

//     fn assert_close(actual: f32, expected: f32, what: &str) {
//         assert!(
//             (actual - expected).abs() < TOLERANCE,
//             "{what}: expected {expected}, got {actual}"
//         );
//     }

//     /// Largest magnitude among bins more than 2 away from every given peak
//     /// (each on-bin peak occupies its own bin plus the Hann window's two
//     /// neighbours).
//     fn max_away_from(mags: &[f32], peaks: &[usize]) -> f32 {
//         mags.iter()
//             .enumerate()
//             .filter(|(i, _)| peaks.iter().all(|&p| (*i as i64 - p as i64).abs() > 2))
//             .map(|(_, &v)| v)
//             .fold(0.0, f32::max)
//     }

//     #[test]
//     fn single_oscillator_gives_peak_equal_to_its_amplitude() {
//         let mut bank = SineOscBank::new(vec![bin_freq(100)], vec![0.5], WT_SIZE, SAMPLE_RATE, CHUNK);
//         let mut analysis = analysis();

//         let chunk = bank.get_sample_chunk().to_vec();
//         let mags = analysis.get_mag_avg_per_chunk(&chunk);

//         assert_close(mags[100], 0.5, "peak");
//         assert_close(mags[99], 0.25, "lower neighbour");
//         assert_close(mags[101], 0.25, "upper neighbour");
//         let floor = max_away_from(mags, &[100]);
//         assert!(floor < FLOOR, "bins away from the peak should be ~0, max was {floor}");
//     }

//     #[test]
//     fn two_oscillators_mix_with_their_own_amplitudes() {
//         let mut bank = SineOscBank::new(
//             vec![bin_freq(100), bin_freq(300)],
//             vec![0.5, 0.2],
//             WT_SIZE,
//             SAMPLE_RATE,
//             CHUNK,
//         );
//         let mut analysis = analysis();

//         let chunk = bank.get_sample_chunk().to_vec();
//         let mags = analysis.get_mag_avg_per_chunk(&chunk);

//         assert_close(mags[100], 0.5, "first oscillator's peak");
//         assert_close(mags[300], 0.2, "second oscillator's peak");
//         let floor = max_away_from(mags, &[100, 300]);
//         assert!(floor < FLOOR, "bins away from both peaks should be ~0, max was {floor}");
//     }

//     /// Two consecutive 4096-sample chunks from one bank must equal a single
//     /// 8192-sample chunk from an identical bank, sample for sample: the
//     /// oscillators' phases carry over from one chunk to the next, so chunk
//     /// boundaries leave no seam (which would be an audible click later).
//     #[test]
//     fn consecutive_chunks_continue_the_phase_seamlessly() {
//         let freqs = vec![bin_freq(37), bin_freq(211)];
//         let amps = vec![0.4, 0.3];
//         let mut two_halves = SineOscBank::new(freqs.clone(), amps.clone(), WT_SIZE, SAMPLE_RATE, CHUNK / 2);
//         let mut one_whole = SineOscBank::new(freqs, amps, WT_SIZE, SAMPLE_RATE, CHUNK);

//         let mut joined = two_halves.get_sample_chunk().to_vec();
//         joined.extend_from_slice(two_halves.get_sample_chunk());
//         let whole = one_whole.get_sample_chunk();

//         for (n, (a, b)) in joined.iter().zip(whole).enumerate() {
//             assert!((a - b).abs() < 1e-6, "sample {n} differs: {a} vs {b}");
//         }
//     }

//     #[test]
//     fn set_frequencies_moves_the_peak() {
//         let mut bank = SineOscBank::new(vec![bin_freq(100)], vec![0.5], WT_SIZE, SAMPLE_RATE, CHUNK);
//         let mut analysis = analysis();

//         bank.set_frequencies(&vec![bin_freq(200)]);
//         let chunk = bank.get_sample_chunk().to_vec();
//         let mags = analysis.get_mag_avg_per_chunk(&chunk);

//         assert_close(mags[200], 0.5, "peak at the new frequency");
//         assert!(mags[100] < FLOOR, "old frequency should be gone, got {}", mags[100]);
//     }

//     #[test]
//     fn zero_amplitude_gives_silence() {
//         let mut bank = SineOscBank::new(vec![bin_freq(100)], vec![0.0], WT_SIZE, SAMPLE_RATE, CHUNK);

//         let chunk = bank.get_sample_chunk();

//         assert!(chunk.iter().all(|&s| s == 0.0), "expected an all-zero chunk");
//     }
// }
