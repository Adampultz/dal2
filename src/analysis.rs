use crate::fft::Fft;
use crate::config::Config;

pub struct MsFft {
    fft: Vec<Fft>,
}

impl MsFft {
    pub fn new(fft_scales: Vec<usize>) {
        let fft = for s in fft_scales.iter() {
            Fft::new(*s); 
        }.collect();
    }
}

pub struct Mssl {
    pub ms_fft: MsFft
}

impl Mssl {
    pub fn new(config: Config) {
        let ms_fft = MsFft::new(config.fft.fft_scales);
    }

    pub fn get_mssl(agent_sample: f32, target_sample: f32) -> Option<f32> {


        None
    }

}