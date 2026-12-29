/**
 * @name Failed extractor invocations
 * @description Gives the command line of compilations for which extraction did not run to completion.
 * @kind diagnostic
 * @id cpp/diagnostics/failed-extractor-invocations
 */

import cpp

string describe(Compilation c) {
  if c.getArgument(1) = "--mimic"
  then result = "compiler invocation " + concat(int i | i > 1 | c.getArgument(i), " " order by i)
  else result = "extractor invocation " + concat(int i | | c.getArgument(i), " " order by i)
}

/** Gets the SARIF severity level that indicates an error. */
private int getErrorSeverity() { result = 2 }

/**
 * Holds if extraction of `c` did not run to completion. A compilation that the frontend abandons,
 * for example at its time limit, terminates normally but extracts nothing from the compiled file.
 */
private predicate aborted(Compilation c) {
  not c.normalTermination() or
  not c.getAFileCompiled().fromSource()
}

from Compilation c
where aborted(c)
select "Extraction aborted for " + describe(c), getErrorSeverity()
