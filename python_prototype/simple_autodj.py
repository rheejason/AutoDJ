#!/usr/bin/env python3
# auto dj for mixing tracks

import numpy as np
import librosa
import soundfile as sf
from scipy import signal
from scipy.signal import butter, filtfilt
from scipy.ndimage import uniform_filter1d

class SimpleDJ:
    def __init__(self, target_bpm=175, sr=44100, fade_bars=32):
        self.target_bpm = target_bpm
        self.sr = sr
        self.fade_bars = fade_bars
        self.fade_beats = fade_bars * 4

    def detect_beats(self, audio, sr):
        # find beats using autocorrelation
        onset_env = librosa.onset.onset_strength(y=audio, sr=sr, hop_length=512)

        win_length = 16
        onset_mean = uniform_filter1d(onset_env, size=win_length, mode='nearest')
        onset_hwr = np.maximum(0, onset_env - onset_mean)

        min_bpm, max_bpm = 160, 190
        hop_length = 512
        min_lag = int((60.0 / max_bpm) * sr / hop_length)
        max_lag = int((60.0 / min_bpm) * sr / hop_length)

        autocorr = np.correlate(onset_hwr, onset_hwr, mode='full')
        autocorr = autocorr[len(onset_hwr)-1:]

        candidates = []
        for lag in range(min_lag, max_lag):
            score = 0
            count = 0
            for i in range(1, min(8, len(autocorr) // lag)):
                if i * lag < len(autocorr):
                    score += autocorr[i * lag]
                    count += 1
            if count > 0:
                score = score / count
            candidates.append((lag, score))

        candidates.sort(key=lambda x: x[1], reverse=True)
        best_lag = candidates[0][0]
        tempo = 60.0 / (best_lag * hop_length / sr)

        original_tempo = tempo
        original_lag = best_lag

        # check for half-time detection
        if tempo < 100:
            double_tempo = tempo * 2
            half_lag = best_lag // 2

            if 160 <= double_tempo <= 190 and half_lag >= min_lag:
                score_half = 0
                count_half = 0
                for i in range(1, min(8, len(autocorr) // half_lag)):
                    if i * half_lag < len(autocorr):
                        score_half += autocorr[i * half_lag]
                        count_half += 1

                score_original = 0
                count_original = 0
                for i in range(1, min(8, len(autocorr) // original_lag)):
                    if i * original_lag < len(autocorr):
                        score_original += autocorr[i * original_lag]
                        count_original += 1

                if count_half > 0:
                    score_half = score_half / count_half
                if count_original > 0:
                    score_original = score_original / count_original

                if score_half > score_original * 0.4:
                    tempo = double_tempo
                    best_lag = half_lag

        elif tempo > 185:
            half_tempo = tempo / 2
            double_lag = best_lag * 2

            if 90 <= half_tempo <= 95 and double_lag <= max_lag:
                score_double = 0
                count_double = 0
                for i in range(1, min(4, len(autocorr) // double_lag)):
                    if i * double_lag < len(autocorr):
                        score_double += autocorr[i * double_lag]
                        count_double += 1

                score_original = 0
                count_original = 0
                for i in range(1, min(4, len(autocorr) // original_lag)):
                    if i * original_lag < len(autocorr):
                        score_original += autocorr[i * original_lag]
                        count_original += 1

                if count_double > 0:
                    score_double = score_double / count_double
                if count_original > 0:
                    score_original = score_original / count_original

                if score_double > score_original * 0.8:
                    tempo = half_tempo
                    best_lag = double_lag

        # find phase offset
        period = best_lag * hop_length / sr
        best_phase = 0
        best_phase_score = 0

        for phase in np.linspace(0, period, 32):
            phase_frames = int(phase * sr / hop_length)
            score = 0
            beat_frame = phase_frames
            while beat_frame < len(onset_hwr):
                score += onset_hwr[beat_frame]
                beat_frame += best_lag

            if score > best_phase_score:
                best_phase_score = score
                best_phase = phase

        # generate beat array
        beats = []
        beat_time = best_phase
        audio_duration = len(audio) / sr

        while beat_time < audio_duration:
            beats.append(beat_time)
            beat_time += period

        return np.array(beats), tempo

    def detect_downbeats(self, beats, audio, sr):
        # every 4th beat is a downbeat
        if len(beats) < 4:
            return beats
        downbeats = beats[::4]
        return downbeats

    def bars_to_seconds(self, num_bars, bpm=None):
        if bpm is None:
            bpm = self.target_bpm
        return num_bars * 4 * 60.0 / bpm

    def seconds_to_bars(self, seconds, bpm=None):
        if bpm is None:
            bpm = self.target_bpm
        return seconds / (4 * 60.0 / bpm)

    def bars_to_samples(self, num_bars, bpm=None, sr=None):
        if bpm is None:
            bpm = self.target_bpm
        if sr is None:
            sr = self.sr
        return int(num_bars * 4 * 60.0 / bpm * sr)

    def validate_bar_alignment(self, time, downbeats, tolerance=0.05):
        if len(downbeats) == 0:
            return False
        nearest_downbeat = downbeats[np.argmin(np.abs(downbeats - time))]
        is_aligned = abs(time - nearest_downbeat) < tolerance
        return is_aligned

    def time_stretch_sola(self, audio, stretch_factor):
        # manual SOLA implementation
        frame_length = 2048
        hop_output = int(frame_length * 0.5)
        hop_input = int(hop_output / stretch_factor)
        search_range = int(frame_length * 0.1)

        output = []
        input_pos = 0

        while input_pos + frame_length < len(audio):
            frame = audio[input_pos:input_pos + frame_length]

            if len(output) > hop_output:
                overlap_len = frame_length - hop_output
                overlap_out = np.array(output[-overlap_len:])

                best_corr = -np.inf
                best_offset = 0

                for offset in range(-search_range, search_range + 1):
                    test_pos = input_pos + offset
                    if 0 <= test_pos <= len(audio) - frame_length:
                        test_frame = audio[test_pos:test_pos + overlap_len]
                        if len(test_frame) == overlap_len:
                            corr = np.dot(overlap_out, test_frame) / (np.linalg.norm(overlap_out) * np.linalg.norm(test_frame) + 1e-10)
                            if corr > best_corr:
                                best_corr = corr
                                best_offset = offset

                frame = audio[input_pos + best_offset:input_pos + best_offset + frame_length]

                fade_in = np.linspace(0, 1, overlap_len)
                fade_out = 1 - fade_in

                output[-overlap_len:] = output[-overlap_len:] * fade_out + frame[:overlap_len] * fade_in
                output.extend(frame[overlap_len:])
            else:
                output.extend(frame)

            input_pos += hop_input

        return np.array(output)

    def find_cue_points(self, audio, downbeats, sr):
        # find good mixing points based on energy
        bar_energy = []

        for i, bar_time in enumerate(downbeats):
            start_sample = int(bar_time * sr)
            if i < len(downbeats) - 1:
                end_sample = int(downbeats[i + 1] * sr)
            else:
                bar_duration = (4 * 60.0 / self.target_bpm)
                end_sample = min(start_sample + int(bar_duration * sr), len(audio))

            if end_sample > start_sample and end_sample <= len(audio):
                segment = audio[start_sample:end_sample]
                energy = np.sqrt(np.mean(segment ** 2))
                bar_energy.append(energy)
            else:
                bar_energy.append(0)

        bar_energy = np.array(bar_energy)

        if len(bar_energy) > 0:
            mean_energy = np.mean(bar_energy)

            start_bar = int(30 * self.target_bpm / (4 * 60))
            start_bar = min(start_bar, len(downbeats) // 4)

            cue_in_bar = start_bar
            for i in range(start_bar, min(start_bar + 16, len(downbeats) - 8)):
                if i < len(bar_energy) and bar_energy[i] < 0.7 * mean_energy:
                    if i + 1 < len(bar_energy):
                        if bar_energy[i+1] < 0.8 * mean_energy:
                            cue_in_bar = i
                            break

            end_search = len(downbeats) - 16
            start_search = max(len(downbeats) // 2, cue_in_bar + 8)

            cue_out_bar = start_search
            for i in range(start_search, min(end_search, len(downbeats) - 4)):
                if i < len(bar_energy) and bar_energy[i] > mean_energy:
                    cue_out_bar = i
                    break

            if cue_out_bar - cue_in_bar < 8:
                cue_out_bar = min(cue_in_bar + 8, len(downbeats) - 4)

            cue_in = downbeats[cue_in_bar] if cue_in_bar < len(downbeats) else 30.0
            cue_out = downbeats[cue_out_bar] if cue_out_bar < len(downbeats) else downbeats[-4] if len(downbeats) > 4 else len(audio) / sr - 8.0
        else:
            cue_in = 30.0
            cue_out = len(audio) / sr - 30.0

        return cue_in, cue_out

    def crossfade(self, track1, track2, sr, fade_beats=16):
        # crossfade with EQ filtering
        fade_duration = int((fade_beats * 60.0 / self.target_bpm) * sr)
        fade_duration = min(fade_duration, len(track1), len(track2))

        fade_out = track1[:fade_duration].copy()
        fade_in = track2[:fade_duration].copy()

        fade_out_curve = np.linspace(1.0, 0.0, fade_duration)
        fade_in_curve = np.linspace(0.0, 1.0, fade_duration)

        nyquist = sr / 2
        filter_segments = 8
        segment_len = fade_duration // filter_segments

        # high-pass filter on outgoing track
        if segment_len > 0 and fade_duration > filter_segments:
            for i in range(filter_segments):
                if i > filter_segments // 2:
                    start_idx = i * segment_len
                    end_idx = min((i + 1) * segment_len, fade_duration)

                    if end_idx > start_idx and end_idx <= len(fade_out):
                        cutoff = 20 + (200 - 20) * ((i - filter_segments // 2) / (filter_segments // 2))
                        cutoff = min(cutoff, nyquist * 0.99)

                        sos = butter(2, cutoff / nyquist, btype='high', output='sos')
                        segment = fade_out[start_idx:end_idx]
                        if len(segment) > 0:
                            fade_out[start_idx:end_idx] = signal.sosfilt(sos, segment)

        # low-pass filter on incoming track
        if segment_len > 0 and fade_duration > filter_segments:
            for i in range(filter_segments):
                if i < filter_segments // 2:
                    start_idx = i * segment_len
                    end_idx = min((i + 1) * segment_len, fade_duration)

                    if end_idx > start_idx and end_idx <= len(fade_in):
                        cutoff = 200 + (nyquist * 0.9 - 200) * (i / (filter_segments // 2))
                        cutoff = min(cutoff, nyquist * 0.99)

                        sos = butter(2, cutoff / nyquist, btype='low', output='sos')
                        segment = fade_in[start_idx:end_idx]
                        if len(segment) > 0:
                            fade_in[start_idx:end_idx] = signal.sosfilt(sos, segment)

        fade_out *= fade_out_curve
        fade_in *= fade_in_curve

        crossfaded = fade_out + fade_in

        # loudness compensation
        compensation = np.sqrt(1.0 / (fade_out_curve**2 + fade_in_curve**2 + 1e-10))
        compensation = np.minimum(compensation, 1.5)
        crossfaded *= compensation

        if len(track2) > fade_duration:
            output = np.concatenate([crossfaded, track2[fade_duration:]])
        else:
            output = crossfaded

        return output

    def mix_songs(self, file1, file2, output_file='mixed_output.wav'):
        # main mixing function
        print("Loading tracks...")

        audio1, sr1 = librosa.load(file1, sr=self.sr, mono=True)
        audio2, sr2 = librosa.load(file2, sr=self.sr, mono=True)

        beats1, tempo1 = self.detect_beats(audio1, self.sr)
        beats2, tempo2 = self.detect_beats(audio2, self.sr)

        print(f"Track 1: {tempo1:.1f} BPM | Track 2: {tempo2:.1f} BPM")

        stretch1 = tempo1 / self.target_bpm
        stretch2 = tempo2 / self.target_bpm

        audio1_stretched = self.time_stretch_sola(audio1, stretch1)
        audio2_stretched = self.time_stretch_sola(audio2, stretch2)

        beats1_stretched = beats1 / stretch1
        beats2_stretched = beats2 / stretch2

        downbeats1_stretched = self.detect_downbeats(beats1_stretched, audio1_stretched, self.sr)
        downbeats2_stretched = self.detect_downbeats(beats2_stretched, audio2_stretched, self.sr)

        cue_in1, cue_out1 = self.find_cue_points(audio1_stretched, downbeats1_stretched, self.sr)
        cue_in2, cue_out2 = self.find_cue_points(audio2_stretched, downbeats2_stretched, self.sr)

        track2_section = audio2_stretched[int(cue_in2 * self.sr):]

        fade_bars = self.fade_bars
        fade_beats = self.fade_beats

        cue_out1_bar = np.argmin(np.abs(downbeats1_stretched - cue_out1))

        if cue_out1_bar > fade_bars:
            fade_start_bar = cue_out1_bar - fade_bars
            fade_start_time = downbeats1_stretched[fade_start_bar]
            track1_prefade = audio1_stretched[:int(fade_start_time * self.sr)]
            track1_fade = audio1_stretched[int(fade_start_time * self.sr):int(cue_out1 * self.sr)]
        else:
            fade_duration_seconds = fade_bars * (4 * 60.0 / self.target_bpm)
            fade_start_time = max(0, cue_out1 - fade_duration_seconds)

            if len(downbeats1_stretched) > 0:
                valid_downbeats = downbeats1_stretched[downbeats1_stretched <= fade_start_time]
                if len(valid_downbeats) > 0:
                    fade_start_time = valid_downbeats[-1]

            track1_prefade = audio1_stretched[:int(fade_start_time * self.sr)]
            track1_fade = audio1_stretched[len(track1_prefade):int(cue_out1 * self.sr)]

        fade_duration = fade_beats * 60.0 / self.target_bpm
        transition_start = len(track1_prefade) / self.sr if len(track1_prefade) > 0 else 0
        transition_end = transition_start + fade_duration

        print(f"Transition at {int(transition_start/60)}:{int(transition_start%60):02d} - {int(transition_end/60)}:{int(transition_end%60):02d}")

        mixed_transition = self.crossfade(track1_fade, track2_section, self.sr, fade_beats)

        if len(track1_prefade) > 0:
            final_mix = np.concatenate([track1_prefade, mixed_transition])
        else:
            final_mix = mixed_transition

        max_amp = np.max(np.abs(final_mix))
        if max_amp > 0.95:
            final_mix = final_mix * (0.95 / max_amp)

        sf.write(output_file, final_mix, self.sr)
        print(f"Done: {output_file}")

        return final_mix


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print("Usage: python simple_autodj.py <song1> <song2> [output] [bpm] [fade_bars]")
        sys.exit(1)

    file1 = sys.argv[1]
    file2 = sys.argv[2]
    output_file = sys.argv[3] if len(sys.argv) > 3 else "mixed_output.wav"
    target_bpm = int(sys.argv[4]) if len(sys.argv) > 4 else 175
    fade_bars = int(sys.argv[5]) if len(sys.argv) > 5 else 32

    dj = SimpleDJ(target_bpm=target_bpm, fade_bars=fade_bars)

    try:
        dj.mix_songs(file1, file2, output_file)
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()