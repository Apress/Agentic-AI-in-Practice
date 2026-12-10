# counterfactual_replay.py
def counterfactual_replay(graph, failed_cfg, node: str,
                          replacement: dict, judge) -> bool:
    """Rewind to the checkpoint just before `node` ran,
    record `replacement` as that node's output, replay the
    rest of the run, and return True if it now passes."""
    history = list(graph.get_state_history(failed_cfg))
    before = next(s for s in reversed(history)
                  if s.next == (node,))
    fork = graph.update_state(before.config, replacement,
                              as_node=node)
    final = graph.invoke(None, fork)
    return judge(final)

def attribution(graph, failures, node, fix, judge) -> float:
    """Share of failures removed by intervening on `node`."""
    fixed = sum(counterfactual_replay(graph, cfg, node,
                                      fix(cfg), judge)
                for cfg in failures)
    return fixed / len(failures)
