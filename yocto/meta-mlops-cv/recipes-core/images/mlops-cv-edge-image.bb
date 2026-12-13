SUMMARY = "Headless Raspberry Pi 5 edge image: root ssh by key over Ethernet and Wi-Fi"

require recipes-core/images/core-image-minimal.bb

IMAGE_FEATURES += "ssh-server-openssh"

# core-image-minimal skips MACHINE_EXTRA_RRECOMMENDS: add its firmware and udev rules, not all
# kernel-modules. brcmfmac is a module in bcm2712_defconfig; the CYW43455 needs its cyw vendor module.
IMAGE_INSTALL += " \
    rsync avahi-daemon wpa-supplicant \
    udev-rules-rpi \
    linux-firmware-rpidistro-bcm43455 linux-firmware-rpidistro-bcm43456 \
    bluez-firmware-rpidistro-bcm4345c0-hcd bluez-firmware-rpidistro-bcm4345c5-hcd \
    kernel-module-brcmfmac kernel-module-brcmfmac-cyw wireless-regdb-static \
    kernel-module-pwm-fan \
"

# Camera: the downstream rp1-cfe driver, the PiSP back end and the official modules' sensors
# (dw9807-vcm: Camera Module 3's focus); udev loads only the one an overlay declares.
IMAGE_INSTALL += " \
    libcamera libcamera-apps \
    kernel-module-rp1-cfe-downstream kernel-module-pisp-be kernel-module-i2c-designware-platform \
    kernel-module-imx219 kernel-module-imx477 kernel-module-imx708 kernel-module-dw9807-vcm \
    kernel-module-imx296 kernel-module-ov5647 \
"

# Python runtime for mlops_cv.edge (rsynced, run with PYTHONPATH): no pip on the device.
IMAGE_INSTALL += " \
    python3-ncnn python3-numpy python3-opencv python3-pyyaml python3-pydantic \
    python3-pydantic-settings python3-mlflow-skinny python3-databricks-sdk \
    python3-opentelemetry-api python3-opentelemetry-sdk python3-opentelemetry-proto \
    python3-opentelemetry-semantic-conventions \
"

# Tracking view: the tracker stack, MediaMTX (WHEP), the ffmpeg CLI and the app's unit on /data.
IMAGE_INSTALL += " \
    python3-scipy python3-supervision python3-trackers mediamtx ffmpeg mlops-cv-edge \
"

# /data: systemd-repart adds an ext4 partition filling the card at first boot (a no-op after).
WKS_FILE = "mlops-cv-edge.wks"
IMAGE_INSTALL += "e2fsprogs-mke2fs"

# Set in kas/local.yml (see kas/local.yml.example).
python () {
    for var in ("MLOPS_CV_WIFI_SSID", "MLOPS_CV_WIFI_PSK", "MLOPS_CV_WIFI_COUNTRY", "MLOPS_CV_ROOT_PUBKEY"):
        if not d.getVar(var):
            bb.fatal(f"{var} is unset: copy yocto/kas/local.yml.example to yocto/kas/local.yml")
}

ROOTFS_POSTPROCESS_COMMAND += "mlops_cv_rootfs_config"

mlops_cv_rootfs_config () {
    # No /data dir: systemd makes the mount point, and a failed mount then can't fill /.
    install -d ${IMAGE_ROOTFS}${nonarch_libdir}/repart.d
    printf '[Partition]\nType=linux-generic\nLabel=data\nFormat=ext4\n' \
        > ${IMAGE_ROOTFS}${nonarch_libdir}/repart.d/50-data.conf
    echo 'LABEL=data /data ext4 defaults,noatime,nofail 0 2' >> ${IMAGE_ROOTFS}${sysconfdir}/fstab

    install -d -m 0700 ${IMAGE_ROOTFS}/root/.ssh
    echo '${MLOPS_CV_ROOT_PUBKEY}' > ${IMAGE_ROOTFS}/root/.ssh/authorized_keys
    chmod 0600 ${IMAGE_ROOTFS}/root/.ssh/authorized_keys

    install -d ${IMAGE_ROOTFS}${sysconfdir}/ssh/sshd_config.d
    printf 'PermitRootLogin prohibit-password\nPasswordAuthentication no\n' \
        > ${IMAGE_ROOTFS}${sysconfdir}/ssh/sshd_config.d/10-root-key-only.conf

    # eth0 gets DHCP from systemd-conf's stock 80-wired.network.
    install -d ${IMAGE_ROOTFS}${sysconfdir}/systemd/network
    printf '[Match]\nName=wlan0\n\n[Network]\nDHCP=yes\n' \
        > ${IMAGE_ROOTFS}${sysconfdir}/systemd/network/80-wlan0.network

    install -d -m 0700 ${IMAGE_ROOTFS}${sysconfdir}/wpa_supplicant
    # country= sets the regulatory domain: without it 5 GHz channels are passive-only
    printf 'country=%s\nnetwork={\n\tssid="%s"\n\tpsk="%s"\n}\n' \
        '${MLOPS_CV_WIFI_COUNTRY}' '${MLOPS_CV_WIFI_SSID}' '${MLOPS_CV_WIFI_PSK}' \
        > ${IMAGE_ROOTFS}${sysconfdir}/wpa_supplicant/wpa_supplicant-wlan0.conf
    chmod 0600 ${IMAGE_ROOTFS}${sysconfdir}/wpa_supplicant/wpa_supplicant-wlan0.conf
    install -d ${IMAGE_ROOTFS}${sysconfdir}/systemd/system/multi-user.target.wants
    ln -sf ${systemd_system_unitdir}/wpa_supplicant@.service \
        ${IMAGE_ROOTFS}${sysconfdir}/systemd/system/multi-user.target.wants/wpa_supplicant@wlan0.service
}
