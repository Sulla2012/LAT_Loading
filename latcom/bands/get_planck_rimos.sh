#!/usr/bin/env bash
# Download the Planck PR2 RIMOs (bandpasses) used by
# latcom/planet_models/planck_uranus_ratio.py into this directory and check them.
set -euo pipefail
cd "$(dirname "$0")"
for f in HFI_RIMO_R2.00.fits LFI_RIMO_R2.50.fits; do
    [ -f "$f" ] || curl -fLO "https://irsa.ipac.caltech.edu/data/Planck/release_2/ancillary-data/$f"
done
md5sum -c <<'EOF'
bb09ac9354dba291b878f2fa945fddbb  HFI_RIMO_R2.00.fits
9970b9a654ed19b6fd05cd3a838d9cf4  LFI_RIMO_R2.50.fits
EOF
