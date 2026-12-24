Installing PyTables when you're not root
========================================

On Linux or macOS you can install PyTables in a Python virtual environment
without changing the system Python. Start in a directory you can write to,
using a Python installation with the ``venv`` module::

    python3 -m venv .venv
    .venv/bin/python -m pip install --only-binary=:all: tables

This installs prebuilt wheels into ``.venv``, so you do not need a compiler
or a separate HDF5 installation. Use the same interpreter to check the
installation and to run your scripts::

    .venv/bin/python -c "import tables; tables.print_versions()"

If pip cannot find a compatible wheel for PyTables or one of its
dependencies, see the :doc:`installation guide <../usersguide/installation>`
for other ways to install prebuilt packages, including conda, mamba,
and pixi. If you need to compile PyTables against your own HDF5
installation, see :ref:`pytables-installation-from-source` for the
build requirements and the ``HDF5_DIR`` setting.

Based on the original recipe by Koen van de Sande.
