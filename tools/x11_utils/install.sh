pip install psutil || true
export DISPLAY=:0
# Install X11 utilities if not present
# if command -v apt-get >/dev/null 2>&1; then
#     sudo apt-get update && sudo apt-get install -y x11-utils || true
# elif command -v yum >/dev/null 2>&1; then
#     sudo yum install -y xorg-x11-utils || true
# elif command -v dnf >/dev/null 2>&1; then
#     sudo dnf install -y xorg-x11-utils || true
# elif command -v pacman >/dev/null 2>&1; then
#     sudo pacman -S --noconfirm xorg-xlsclients || true
# elif command -v zypper >/dev/null 2>&1; then
#     sudo zypper install -y xorg-x11-utils || true
# fi
