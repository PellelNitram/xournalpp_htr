# Based on `INSTALL_LINUX.sh` file.

# ====================
# Installation process
# ====================

uv sync --extra hf
uv run xournalpp-htr-configure

# ========
# Feedback
# ========

echo
echo "==========================================="
echo "==========================================="
echo "==========================================="
echo
echo "Installation complete"
echo
