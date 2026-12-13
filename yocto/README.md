# Edge image (Yocto)

A headless Yocto 6.0 "wrynose" image for the Raspberry Pi 5, reachable as `root@raspberrypi5.local`
by ssh key over Ethernet and Wi-Fi. It carries the camera stack (`rpicam-vid`) and the Python
runtime `mlops_cv.edge` needs, so it can run the edge tools
([docs/edge.md](../docs/edge.md#set-up-the-pi)) or stream its camera to the desktop's streaming
pipeline ([docs/streaming.md](../docs/streaming.md#example-streaming-from-an-edge-devices-camera-raspberry-pi-5));
the code itself is rsynced. `kas/pi5.yml` pins the layers,
`meta-mlops-cv/` holds the image and Python recipes.

What `meta-mlops-cv/` adds on top of the layers:

| Recipe | What |
|---|---|
| `python3-ncnn`, `python3-scipy` | upstream's prebuilt cp314 aarch64 wheels (`python3-wheel.inc` unzips them) |
| `python3-supervision`, `python3-trackers`, `python3-pydeprecate` | the tracker stack, from their wheels |
| `python3-mlflow-skinny`, `python3-pydantic-settings`, … | the rest of `mlops_cv.edge`'s runtime |
| `mediamtx` | the release binary; serves only WebRTC (WHEP, :8889) and reads MPEG-TS from `/run/mediamtx/view.sock` (path `view`); its unit is pinned to core 0 |
| `mlops-cv-edge` | `mlops-cv-edge.service`, which runs the live tracking application from `/data` (below) |
| `systemd_%.bbappend` | turns on `systemd-repart` (below) |

The image also carries the `ffmpeg` CLI. `files/wic/mlops-cv-edge.wks` is meta-raspberrypi's card
layout on a GPT table, which `systemd-repart` needs.

## Prerequisites

- Docker (rootful) and [`kas-container`](https://github.com/siemens/kas/blob/5.5/kas-container)
  5.5 on `PATH`; it runs the build in `ghcr.io/siemens/kas/kas:5.5`, so the host distro doesn't matter.
- About 140 GB of disk and a few hours for the first build. Yocto asks for 32 GB of RAM;
  `kas/pi5.yml` caps `BB_NUMBER_THREADS`/`PARALLEL_MAKE` at 12 so a 30 GB host doesn't run out.

## Configure

```bash
cp kas/local.yml.example kas/local.yml   # gitignored
```

Fill in the Wi-Fi SSID/PSK/country and the root ssh public key (generate one). The firmware
detects an official camera module; for one it misses (a clone, a third-party board), uncomment
the `RPI_EXTRA_CONFIG` line with its sensor's overlay.

## Build

Run from `yocto/`. Everything except the layer sources lives outside the repo:

```bash
export KAS_WORK_DIR=~/yocto/mlops-cv-pi5   # layer checkouts and build/ (tmp, buildhistory)
export DL_DIR=~/yocto/downloads             # shared across Yocto projects
export SSTATE_DIR=~/yocto/sstate-cache      # shared across Yocto projects
kas-container build kas/pi5.yml:kas/local.yml
```

The image lands in `$KAS_WORK_DIR/build/tmp/deploy/images/raspberrypi5/`. A change to
`local.yml` rebuilds in minutes from sstate.

## Flash

Find the card with `lsblk -d -o NAME,SIZE,TRAN,RM,MODEL`: it is the new removable (`RM 1`)
entry of the card's size, `sdX` behind a USB reader or `mmcblk0` in a built-in slot. Write to
the whole disk, not a partition. A desktop automounts the card's partitions: unmount them first
(`lsblk $CARD` shows no mountpoints after). `bmaptool` is in the `bmap-tools` package on most
distros; `dd` needs nothing.

```bash
CARD=/dev/sdX                # the whole card from lsblk, e.g. /dev/sda or /dev/mmcblk0
sudo umount $CARD?*          # every partition: sda1, sda2… (mmcblk0p1…); "not mounted" is harmless
cd $KAS_WORK_DIR/build/tmp/deploy/images/raspberrypi5
sudo bmaptool copy mlops-cv-edge-image-raspberrypi5.rootfs.wic.bz2 $CARD
# or: bzcat mlops-cv-edge-image-raspberrypi5.rootfs.wic.bz2 | sudo dd of=$CARD bs=4M conv=fsync status=progress
sync && udisksctl power-off -b $CARD  # eject safely
```

## First boot

```bash
ssh-keygen -R raspberrypi5.local   # a reflash generates new host keys
ssh root@raspberrypi5.local
```

## /data and the edge service

At first boot `systemd-repart` adds an ext4 partition labelled `data` that fills the rest of the
card, and fstab mounts it at `/data` (a no-op on later boots). Code, `.env`, models and frames go
to `/data/mlops-cv` ([docs/edge.md](../docs/edge.md#set-up-the-pi)).

`mlops-cv-edge.service` is enabled. It runs `python3 -m mlops_cv.edge.track_view` from
`/data/mlops-cv`, which reads its settings from `/data/mlops-cv/.env` like any checkout. It is
skipped while `/data/mlops-cv` is missing and restarts every 3 s on exit, so a checkout without
`track_view` loops until it lands. Stop it before a measurement session:

```bash
systemctl stop mlops-cv-edge
journalctl -u mlops-cv-edge -u mediamtx -b   # its log and MediaMTX's
```

A reflash rewrites the whole partition table: `/data` comes back empty. Everything on it is
rebuildable (rsync the code, pull the model, copy the frames).
