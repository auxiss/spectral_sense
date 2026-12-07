


# Spectral Sense

An SDR application for automatically detecting, identifying (with ML) and monitoring transmissions across a wide frequency spectrum.

## Overview

This application is built around two core components: **Scanner** and **Observer**. Together, they provide a workflow for discovering transmissions across a selected frequency range allowing you to monitor multiple channels and decode when active.

### Scanner
![Scanner interface](images/scanner.png)

The Scanner automatically sweeps across a user-selected frequency range to detect transmissions. It supports scanning across the full SDR's supported spectrum, allowing users to select specific frequency ranges depending on their needs.

When a transmission is detected, the scanner identifies key signal characteristics, including:

- **Center frequency** — the frequency at which the detected signal is centered.
- **Bandwidth** — the estimated bandwidth occupied by the signal.

Detected signals are then collected into a channel list, which can be used by the Observer.

### Observer
![Observer interface](images/observer.png)

The Observer takes the channels discovered by the Scanner and turns them into a monitoring workflow.


The Observer provides functionality for:

- **Automatic channel hopping and activity detection** — select multiple channels and automatically switch to whichever is currently transmitting.
- **Recording** — capture short recordings of active transmissions for modulation type identification by the ml classifier or user
- **Demodulation** — demodulate transmissions using a selected modulation type.
- **Audio playback** — listen to demodulated transmissions.

### Supported Hardware

- RTL-SDR

### Planned Features

- Text output from decoded transmissions.
- Map-based visualization of decoded location information.
- dual sdr support (to run scanner and observer at the same time)



## Installation
- linux:
    1. clone repo.
    2. run: "bash linux_install.sh" in the repo folder

- windown:
    1. clone repo
    2. run "win_install.bat" in the repo folder
