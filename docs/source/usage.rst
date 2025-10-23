Usage
=====

Installation
------------

The package can be installed from source with ``pip`` once the repository has
been cloned::

   pip install -e .

The optional requirements listed in :file:`requirements.txt` can be installed to
reproduce the development environment::

   pip install -r requirements.txt

Building the documentation
--------------------------

To build the HTML documentation locally, install the documentation
requirements and run ``sphinx-build``::

   pip install -r docs/requirements.txt
   sphinx-build -b html docs/source docs/build/html

After the build finishes the HTML pages will be available in
:file:`docs/build/html/index.html`.

Command line interface
----------------------

The project distributes a console script named ``cytophenograph``. Once the
package is installed it can be invoked from the command line to run the default
analysis workflow::

   cytophenograph --help

Refer to the :ref:`api-reference` for module level details and
interfaces that can be re-used in your own Python scripts.
