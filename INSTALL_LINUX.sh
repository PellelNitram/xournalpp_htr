# ====================
# Installation process
# ====================

uv sync
uv run pre-commit install
uv run xournalpp_htr setup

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
echo "Run commands in the environment with:"
echo "\"uv run <command>\""
echo
