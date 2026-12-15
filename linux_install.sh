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

python3 -m venv venv
./venv/bin/python -m pip install --upgrade pip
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
