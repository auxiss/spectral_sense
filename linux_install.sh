#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

echo "Choose the Spectral Sense front end to install:"
echo "  d) Desktop"
echo "  w) Web"
echo "  b) Both"
read -r -p "Selection [d/w/b]: " choice

case "$choice" in
    d|D) mode=desktop; extra=desktop ;;
    w|W) mode=web; extra=web ;;
    b|B) mode=both; extra="desktop,web" ;;
    *) echo "Invalid selection."; exit 1 ;;
esac

sudo apt update
sudo apt install -y librtlsdr0 rtl-sdr

python3 -m venv venv
./venv/bin/python -m pip install --upgrade pip

has_nvidia_gpu() {
    for vendor_file in /sys/bus/pci/devices/*/vendor; do
        [ -r "$vendor_file" ] || continue
        if grep -qi '^0x10de$' "$vendor_file"; then
            class_file="${vendor_file%/vendor}/class"
            if [ -r "$class_file" ] && grep -qi '^0x03[[:xdigit:]]\{4\}$' "$class_file"; then
                return 0
            fi
        fi
    done
    return 1
}

if has_nvidia_gpu; then
    echo "NVIDIA hardware detected; installing the standard PyTorch package."
else
    echo "No NVIDIA hardware detected; installing CPU-only PyTorch."
    ./venv/bin/python -m pip install \
        --index-url https://download.pytorch.org/whl/cpu \
        --upgrade --force-reinstall "torch>=2.0"
fi

./venv/bin/python -m pip install ".[${extra}]"

cat > run.sh <<EOF
#!/usr/bin/env bash
set -e
cd "\$(dirname "\$0")"
INSTALL_MODE="${mode}"
if [ "\$INSTALL_MODE" = both ]; then
    echo "Choose what to run (desktop or web):"
    read -r -p "Selection: " INSTALL_MODE
fi
case "\$INSTALL_MODE" in
    desktop) exec ./venv/bin/spectral-sense-desktop ;;
    web) exec ./venv/bin/spectral-sense-web ;;
    *) echo "Invalid selection."; exit 1 ;;
esac
EOF
chmod +x run.sh

echo "Installation complete. Run ./run.sh to launch the selected front end."
