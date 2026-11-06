use crate::config::Config;
use crate::fft::Fft;
use rustfft::num_complex::Complex;
pub struct Yin {
    audio_chunk_size: usize,
    window_size: usize,
    fft: Fft,
    audio_chunk: Vec<f32>,
    audio_win: Vec<f32>,
    audio_chunk_spectrum: Vec<Complex<f32>>,
    audio_win_spectrum: Vec<Complex<f32>>,
    cross_spectrum: Vec<Complex<f32>>,
    prefix_sum: Vec<f32>,
    r_audio_buf: Vec<f32>,
    tau_max: usize,
    tau_min: usize,
    difference_vals: Vec<f32>,
    cmnd: Vec<f32>,
    dip_thresh: f32,
    sample_rate: usize,
    freq: f32,
    dip_idx: usize,
}

impl Yin {
    pub fn new(config: &Config) -> Self {
        let audio_chunk_size = config.fft.audio_chunk_size;
        let fft = Fft::new(audio_chunk_size);
        let num_fft_bins = audio_chunk_size / 2 + 1;
        let tau_max = (config.audio.sample_rate as f32 / config.env.freq_min_hz).ceil() as usize;
        let tau_min = (config.audio.sample_rate as f32 / config.env.freq_max_hz).floor() as usize;
        let window_size = audio_chunk_size - tau_max;
        let audio_chunk = vec![0.0_f32; audio_chunk_size];
        let audio_win = vec![0.0_f32; audio_chunk_size];
        let audio_chunk_spectrum = vec![Complex::new(0.0, 0.0); num_fft_bins];
        let audio_win_spectrum = vec![Complex::new(0.0, 0.0); num_fft_bins];
        let cross_spectrum = vec![Complex::new(0.0, 0.0); num_fft_bins];
        let prefix_sum = vec![0.0_f32; audio_chunk_size + 1];
        let r_audio_buf = vec![0.0_f32; audio_chunk_size];
        let difference_vals = vec![0.0_f32; tau_max + 1];
        let mut cmnd = vec![0.0_f32; tau_max + 1];
        let dip_thresh = config.analysis.yin_dip_thresh;
        let sample_rate = config.audio.sample_rate;
        cmnd[0] = 1.0;

        Self {
            audio_chunk_size,
            window_size,
            fft,
            audio_chunk,
            audio_win,
            audio_chunk_spectrum,
            audio_win_spectrum,
            prefix_sum,
            cross_spectrum,
            r_audio_buf,
            tau_max,
            tau_min,
            difference_vals,
            cmnd,
            dip_thresh,
            sample_rate,
            freq: 0.0,
            dip_idx: 0,
        }
    }

    pub fn get_freq(&mut self, audio_chunk: &[f32]) -> f32{
        self.difference(audio_chunk);
        cmnd(&mut self.cmnd, &self.difference_vals);
        self.dip_idx = dip_search(&self.cmnd, self.dip_thresh, self.tau_min);
        self.freq = get_freq(self.dip_idx, &mut self.difference_vals, self.tau_max, self.sample_rate);
        self.freq
    }

    // Must be called after get_freq
    pub fn get_confidence(&self) ->f32 {
        1.0 - self.cmnd[self.dip_idx]
    }

    // Must be called after get_freq
    pub fn get_rms(&self) ->f32 {
        (self.prefix_sum[self.audio_chunk_size] / self.audio_chunk_size as f32).sqrt()
    } 

    fn difference(&mut self, audio_chunk: &[f32]) {
        self.audio_chunk.copy_from_slice(&audio_chunk);
        self.audio_win[..self.window_size].copy_from_slice(&audio_chunk[..self.window_size]);
        self.audio_win[self.window_size..].fill(0.0);
        self.fft
            .process_forward(&mut self.audio_chunk, &mut self.audio_chunk_spectrum);
        self.fft
            .process_forward(&mut self.audio_win, &mut self.audio_win_spectrum);
        for (i, c) in self.cross_spectrum.iter_mut().enumerate() {
            *c = self.audio_win_spectrum[i].conj() * self.audio_chunk_spectrum[i]
        }
        self.fft
            .process_inverse(&mut self.cross_spectrum, &mut self.r_audio_buf);
        // Normalize values after FFT inverse
        for val in self.r_audio_buf.iter_mut() {
            *val /= self.audio_chunk.len() as f32
        }
        for (i, val) in audio_chunk.iter().enumerate() {
            self.prefix_sum[i + 1] = val * val + self.prefix_sum[i]
        }
        let e_0 = self.prefix_sum[self.window_size];
        // Calculate the difference per tau
        for (i, val) in self.difference_vals.iter_mut().enumerate() {
            *val = (e_0 + (self.prefix_sum[i + self.window_size] - self.prefix_sum[i])
                - 2.0 * self.r_audio_buf[i])
                .max(0.0)
        }
    }
}

fn cmnd(cmnd_buf: &mut [f32], difference_buf: &[f32]) {
    let mut running_sum = 0.0_f32;
    for (i, val) in cmnd_buf[1..].iter_mut().enumerate() {
        let t = i + 1;
        let diff = difference_buf[t];
        running_sum += diff;
        if running_sum != 0.0 {
            *val = diff * t as f32 / running_sum
        } else {
            *val = 1.0
        }
    }
}

fn dip_search(cmnd_buf: &[f32], dip_thresh: f32, tau_min: usize) -> usize {
    let mut bottom_idx = tau_min;
    let mut bottom_val = f32::INFINITY;
    let mut bottom_val_fallback = f32::INFINITY;
    let mut bottom_idx_fallback = tau_min;
    for (t, v) in cmnd_buf[tau_min..].iter().enumerate() {
        let val = *v;
        let tau = t + tau_min;
        if val < bottom_val_fallback {
            bottom_val_fallback = val;
            bottom_idx_fallback = tau;
        }

        if val < dip_thresh && val < bottom_val {
            bottom_val = val;
            bottom_idx = tau;
        } else if bottom_val != f32::INFINITY && val > bottom_val {
            break;
        }
    }

    if bottom_val == f32::INFINITY {
        bottom_idx = bottom_idx_fallback
    }

    bottom_idx
}

fn get_freq(
    bottom_idx: usize,
    difference_vals: &Vec<f32>,
    tau_max: usize,
    sample_rate: usize,
) -> f32 {
    let mut offset = 0.0_f32;
    if bottom_idx != tau_max {
        let a = difference_vals[bottom_idx - 1];
        let b = difference_vals[bottom_idx];
        let c = difference_vals[bottom_idx + 1];
        let denom = a - 2.0 * b + c;
        if denom != 0.0 {
            offset = 0.5 * (a - c) / denom;
        };
    }
    let freq = sample_rate as f32 / (bottom_idx as f32 + offset);
    freq
}
