:author: AskJakobsen
:date: 2012-06-01 09:31:14

==========================
Tailoring ``atexit`` hooks
==========================

In some situations you may want to tailor the typical messages that PyTables
outputs::

    UnclosedFileWarning: Closing remaining open file: /tmp/prova.h5

The responsible of this behaviour is the ``close_all()`` method of
``tables.file._open_files``, which is registered via :func:`atexit.register`
Python function. It issues an ``UnclosedFileWarning`` for each file that is
still open and then closes it.
Python provides `atexit.unregister()
<https://docs.python.org/3/library/atexit.html#atexit.unregister>`_ to remove
registered cleanup functions. You can also register a new function to tailor
the existing behaviour while keeping PyTables' cleanup function registered.
For example, if you register this function::

    def my_close_open_files(verbose):
        from packaging.version import Version

        open_files = tables.file._open_files

        are_open_files = len(open_files) > 0

        if verbose and are_open_files:
            sys.stderr.write("Closing remaining open files:")

        if Version(tables.__version__) >= Version("3.1.0"):
            # make a copy of the open_files.handlers container for the iteration
            handlers = list(open_files.handlers)
        else:
            # for older versions of pytables, setup the handlers list from the
            # keys
            keys = open_files.keys()
            handlers = []
            for key in keys:
                handlers.append(open_files[key])

        for fileh in handlers:
            if verbose:
                sys.stderr.write("%s..." % fileh.filename)

            fileh.close()

            if verbose:
                sys.stderr.write("done")

        if verbose and are_open_files:
            sys.stderr.write("\n")

    import sys, atexit
    atexit.register(my_close_open_files, False)

then, you won't get the closing messages anymore because the new registered
function is executed before the existing one.
If you want the messages back again, just set the verbose parameter to true.

You can also use the ``atexit`` hooks to perform other cleanup functions as
well.
