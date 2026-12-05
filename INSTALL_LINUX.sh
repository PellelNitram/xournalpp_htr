# ====================
# Installation process
# ====================

uv sync
uv run xournalpp-htr-configure
uv run pre-commit install

cd plugin
bash copy_to_plugin_folder.sh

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
