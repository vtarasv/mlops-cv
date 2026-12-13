# systemd-repart creates /data at first boot; repart needs openssl.
PACKAGECONFIG:append = " repart openssl"
