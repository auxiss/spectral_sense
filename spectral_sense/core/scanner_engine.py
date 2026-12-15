from . import rtl_sdr_device as RTL_sdr_device
import numpy as np
from . import helpers as mf
import threading
from . import swip
from . import utils
import time


class scanner:
    def __init__(self,sample_rate, 
                 min_freq, max_freq, 
                 smothnes=50, 
                 gain=0, 
                 threshold=7, 
                 beacon_bandwidth=10e3, 
                 outer_cut = 400e3, 
                 dc_spike_cut = 5e3,
                 dynamic_thershold = False,
                 neighbors = 100e6,       # bins on EACH side used for the local mean
                 sdr_device=None
                 ):
        
        
        self.running = True



        self.max_hold_power = None

        self.full_spectrum_power = None
        self.full_spectrum = None

        self.beacons = []


        #sdr paramiters
        self.center_freq = min_freq
        self.sample_rate = sample_rate
        self.gain = gain
        self.sampleSize = 1024*1
        self._owns_sdr = sdr_device is None
        self.SD = sdr_device or RTL_sdr_device.rtl_sdr_device()
        self.SD.set_sample_rate(self.sample_rate)
        self.SD.set_center_freq(self.center_freq)
        self.SD.set_gain_percent(self.gain)
        print(f"sdr divece initialized")


        #config prams
        self.min_freq = min_freq
        self.max_freq = max_freq
        self.beacon_bandwidth = beacon_bandwidth  # Hz
        self.starting_threshold = threshold       # user offset (dB)
        self.threshold = self.starting_threshold  # single number (mean of the curve)
        self.threshold_curve = None               # per-bin curve, set after the first sweep
        self.neighbors = self.sampleSize
        self.smothnes = smothnes #avring
        self.dynamic_thershold = dynamic_thershold
        self._config_lock = threading.Lock()
        self._pending_config = {}

        

        self.outer_cut = outer_cut
        self.dc_spike_cut = dc_spike_cut
        self.step_size = (self.sample_rate / 2 - (self.dc_spike_cut + self.outer_cut))
        self.total_steps= self.max_freq / self.step_size

        print(f"\nstep size:\t\t {utils.freq_to_text(self.step_size)}")

        self.freq_resolution = self.sample_rate / self.sampleSize
        print(f"frequency resolution: {utils.freq_to_text(self.freq_resolution)}")



        self.common_freqs = np.arange(min_freq, max_freq, self.freq_resolution)
        self.swip = swip.full_speqtrum(common_freqs=self.common_freqs)



        

    def scan(self,  center_frequency_callback=None):
        while self.running:
            self._apply_pending_config()
            restart_sweep = False
            for center_freq in np.arange(self.min_freq, self.max_freq, self.step_size):
                if not self.running:
                    break

                if self._apply_pending_config():
                    restart_sweep = True
                    break

                if center_frequency_callback is not None:
                    center_frequency_callback(center_freq)

                self.center_freq = float(center_freq)
                self.SD.set_center_freq(self.center_freq)

                self.percentage = int(((self.center_freq - self.min_freq) / (self.max_freq - self.min_freq)) * 100)

                power_sum = None
                for i in range(self.smothnes):
                    iq = self.SD.read_samples(self.sampleSize)
                    fft_freqs, power_spectrum = mf.fft(
                        samples=iq,
                        sample_rate=self.sample_rate,
                        center_freq=self.center_freq,
                    )

                    if power_sum is not None:
                        power_sum += power_spectrum
                    else:
                        power_sum = power_spectrum

                if power_sum is None:
                    raise RuntimeError("scanner received no spectrum samples")
                avrage_power = power_sum / self.smothnes

                filtered_freqs, filtered_power = mf.remove_artifacts(
                    fft_freqs,
                    avrage_power,
                    dc_spike_cut=self.dc_spike_cut,
                    outer_cut=self.outer_cut,
                )
                self.swip.add(
                    power_spectrum=filtered_power,
                    frequencies=filtered_freqs
                )

            if restart_sweep:
                continue
            break

        if self.running:
            #print("lap complited")
            self.full_spectrum_power = self.swip.get_full_spectrum_power().copy()
            self.full_spectrum = self.swip.get_full_spectrum()
            self._update_max_hold()
            self._update_threshold()

    def update_config(self, **changes):
        allowed = {
            "sample_rate",
            "min_freq",
            "max_freq",
            "smothnes",
            "gain",
            "threshold",
            "dynamic_thershold",
        }
        unknown = set(changes) - allowed
        if unknown:
            raise ValueError(f"unsupported scanner settings: {sorted(unknown)}")
        with self._config_lock:
            self._pending_config.update(changes)

    def _apply_pending_config(self):
        with self._config_lock:
            changes = self._pending_config
            self._pending_config = {}

        if not changes:
            return False

        sweep_changed = False
        if "sample_rate" in changes and changes["sample_rate"] != self.sample_rate:
            self.sample_rate = float(changes["sample_rate"])
            self.SD.set_sample_rate(self.sample_rate)
            sweep_changed = True
        if "min_freq" in changes and changes["min_freq"] != self.min_freq:
            self.min_freq = float(changes["min_freq"])
            sweep_changed = True
        if "max_freq" in changes and changes["max_freq"] != self.max_freq:
            self.max_freq = float(changes["max_freq"])
            sweep_changed = True
        if "smothnes" in changes:
            self.smothnes = int(changes["smothnes"])
        if "gain" in changes and changes["gain"] != self.gain:
            self.gain = changes["gain"]
            self.SD.set_gain_percent(self.gain)
        if "threshold" in changes:
            self.starting_threshold = float(changes["threshold"])
        if "dynamic_thershold" in changes:
            self.dynamic_thershold = bool(changes["dynamic_thershold"])

        if sweep_changed:
            self.step_size = self.sample_rate / 2 - (self.dc_spike_cut + self.outer_cut)
            self.freq_resolution = self.sample_rate / self.sampleSize
            self.common_freqs = np.arange(self.min_freq, self.max_freq, self.freq_resolution)
            if self.common_freqs.size < 2:
                raise ValueError("scan range must contain at least two frequency bins")
            self.swip = swip.full_speqtrum(common_freqs=self.common_freqs)
            self.full_spectrum = None
            self.full_spectrum_power = None
            self.max_hold_power = None
            self.threshold_curve = None
        elif self.max_hold_power is not None:
            self._update_threshold()
        return sweep_changed

        

    def _update_max_hold(self):

        if self.max_hold_power is None:
            self.max_hold_power = self.full_spectrum_power.copy()
        else:
            self.max_hold_power = np.maximum(
                self.max_hold_power,
                self.full_spectrum_power,
            )

        


    def close(self):
        print("swiper shuting down")
        self.running = False
        if self._owns_sdr:
            self.SD.close()




    def get_frame(self):
        frame= {
            "power": self.full_spectrum_power,
            "freqs": self.full_spectrum,
            "max"  : self.max_hold_power,
            "threshold": self.threshold_curve,
        }
        return frame

    def get_current_frame(self):
        frame = {
            "power": self.swip.get_full_spectrum_power(),
            "freqs": self.swip.get_full_spectrum()
        }
        return frame

    def _update_threshold(self):
        """
        Builds the localized threshold curve:

            curve[i] = mean of the neighbouring max-hold bins + user offset

        self.threshold_curve : full per-bin curve (used for beacon detection and plotting)
        self.threshold       : mean of the curve, a single number (used to colour the waterfall)
        """
        if self.dynamic_thershold:
            baseline = mf.local_mean_curve(self.max_hold_power, self.neighbors)
        else:
            baseline = np.zeros_like(self.max_hold_power, dtype=float)

        self.threshold_curve = baseline + self.starting_threshold
        self.threshold = float(np.mean(self.threshold_curve))

        #print(self.threshold)

    def get_beacons(self):
        #print(f"{self.max_hold_power[50]}")
        return mf.finde_beacons(self.max_hold_power, self.full_spectrum, self.threshold_curve)
        

    def get_current_center_freq(self):
        return self.SD.info["center_freq"]

    def get_percentage(self):
        return self.percentage

    def get_threshold(self):
        # single number: mean of the threshold curve
        return self.threshold

    def get_threshold_curve(self):
        return self.threshold_curve
        


    



if __name__ == "__main__":




    scnr = scanner(
        sample_rate=2.4e6,
        min_freq=88e6,
        max_freq=110e6,
        smothnes=10,
        gain=20,
        threshold=2,
        beacon_bandwidth=100e3,
        outer_cut = 400e3, 
        dc_spike_cut = 5e3,
        dynamic_thershold = True,
        neighbors = 100

    )

    N_scanns = 5    

    #for i in range(N_scanns):
        #print(f"{i}/{N_scanns}",end='')
        #water_fall_image = []

    scnr.scan()
    beacons = scnr.get_beacons()
    frame = scnr.get_frame()


    print(f"detected {len(beacons)} tansminion sources")


    freqs = frame["freqs"]
    power = frame["power"]

    #water_fall_image.append(frame)

    #utils.plot_spectrum(power, freqs, beacons)

    #utils.plot_waterfall(water_fall_image)

    scnr.close()