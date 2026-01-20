# AutoDJ

An Android app that automatically mixes music tracks together. Built for ECE 420 (Mobile Applications for DSP Lab).

The app analyzes two songs, figures out their tempos, syncs them up, and crossfades between them—basically what a DJ does, but automated.

<p align="center">
  <img src="app_ui.png" alt="AutoDJ App Interface" width="700"/>
</p>

## Video Demo

[![AutoDJ Demo Video](https://img.youtube.com/vi/RwVcSH4GxVI/0.jpg)](https://www.youtube.com/watch?v=RwVcSH4GxVI)

*(Click the image above to watch on YouTube)*

## How It Works

The mixing process breaks down into a few core problems:

**Tempo Detection** — The app needs to know how fast each song is. I used autocorrelation on the onset strength signal (basically, how "loud" each moment is) to find the periodicity. The tricky part is handling half-time and double-time errors, which I tuned specifically for Drum & Bass (160-190 BPM range). Gets within ±2 BPM on test tracks.

**Time Stretching** — Once you know the tempos, you need to speed up or slow down one track to match the other. The naive approach (just resampling) changes the pitch, which sounds terrible. I implemented SOLA (Synchronous Overlap-Add), which chops the audio into overlapping frames and uses cross-correlation to find where to splice them back together. The result sounds natural.

**Cue Point Selection** — A good DJ doesn't just start mixing anywhere. The app analyzes per-bar energy levels to find quiet intro sections (good entry points) and high-energy drops (good exit points).

**EQ Crossfading** — Simple volume crossfades cause frequency buildup that sounds muddy. Instead, I use complementary Butterworth filters—low-pass on the outgoing track, high-pass on the incoming one—so the frequencies hand off cleanly.

## Project Structure

I prototyped everything in Python first, then ported to Java for the Android app.

**Core DSP implementations:**
- [SimpleBPMDetector.java](android_app/app/src/main/java/com/ece420/lab1/SimpleBPMDetector.java) — tempo detection and cue point analysis
- [SOLATimeStretcher.java](android_app/app/src/main/java/com/ece420/lab1/dsp/SOLATimeStretcher.java) — pitch-preserving time stretching
- [ButterworthFilter.java](android_app/app/src/main/java/com/ece420/lab1/dsp/ButterworthFilter.java) — IIR filter implementation for EQ crossfading
- [EQCrossfader.java](android_app/app/src/main/java/com/ece420/lab1/dsp/EQCrossfader.java) — applies the filters during transitions

**Python prototype:** [python_prototype/simple_autodj.py](python_prototype/simple_autodj.py)

## Documentation

- [Presentation Slides](./AutoDJ_Presentation.pdf)
- [Final Report](./AutoDJ_FinalReport.pdf)