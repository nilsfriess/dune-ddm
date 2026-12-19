# Run on every input file by doxygen (INPUT_FILTER in doc/Doxyfile): turns the
# space or line end after e.g. and i.e. into an escaped space, so that the dot
# does not end the brief description, which doxygen takes to be the first
# sentence of a comment.
s/(e\.g|i\.e)\.( |$)/\1.\\ /g
