"""Pass valid node collections through normalization and the real tool wrapper."""

import json
from types import SimpleNamespace

import networkx as nx
import pytest

from aag.computing_engine.networkx_server import dynamic_tool_registry as registry
from aag.computing_engine.networkx_server.parameter_utils import normalize_parameters


def invoke(function, graph, **arguments):
    name = 'run_' + function.__name__
    schema = registry.generate_input_schema(function)
    normalized = normalize_parameters(name, arguments, {'input_schema': schema})
    tool = registry._create_tool_function(name, function,
        lambda: SimpleNamespace(graph=graph), lambda f: f)
    return normalized, json.loads(tool(**normalized))


@pytest.fixture
def graph():
    result = nx.Graph()
    result.add_edges_from([('site:hub', 'site:left'), ('site:left', 'site:right'),
                          ('site:right', 'site:hub'), ('site:hub', 'site:leaf')])
    result.add_node('site:isolated')
    return result


@pytest.mark.parametrize('function', [nx.clustering, nx.triangles])
@pytest.mark.parametrize('nodes', [
    ['site:hub'], ['site:hub', 'site:leaf', 'site:isolated'], [],
])
def test_node_lists_select_exactly_the_requested_nodes(graph, function, nodes):
    normalized, output = invoke(function, graph, nodes=nodes)
    assert normalized['nodes'] == nodes
    assert isinstance(normalized['nodes'], list)
    assert output['success'] is True
    assert set(output['result']) == set(nodes)
    if 'site:hub' in nodes:
        expected = 1 / 3 if function is nx.clustering else 1
        assert output['result']['site:hub'] == pytest.approx(expected)
    for node in ('site:leaf', 'site:isolated'):
        if node in nodes:
            assert output['result'][node] == 0


@pytest.mark.parametrize('function', [nx.clustering, nx.triangles])
@pytest.mark.parametrize('selector', ['site:hub', None])
def test_single_node_and_all_node_selection_keep_their_meaning(graph, function, selector):
    normalized, output = invoke(function, graph, nodes=selector)
    assert normalized['nodes'] == selector
    assert output['success'] is True
    expected = 1 / 3 if function is nx.clustering else 1
    if selector is None:
        assert set(output['result']) == set(graph)
        assert output['result']['site:hub'] == pytest.approx(expected)
        assert output['result']['site:isolated'] == 0
    else:
        assert output['result'] == pytest.approx(expected)


def test_numeric_node_labels_in_collections_follow_existing_string_id_convention():
    graph = nx.cycle_graph(['1', '2', '3'])
    normalized, output = invoke(nx.clustering, graph, nodes=[1, 2])
    assert normalized['nodes'] == ['1', '2']
    assert output['success'] is True
    assert output['result'] == {'1': 1.0, '2': 1.0}


@pytest.fixture
def cycle_graph():
    graph = nx.DiGraph([('start:0', 'end:1'), ('cycle:p', 'cycle:q'),
                        ('cycle:q', 'cycle:r'), ('cycle:r', 'cycle:p')])
    return graph


@pytest.mark.parametrize('source', [['start:0', 'cycle:p'], 'cycle:p', None])
def test_cycle_search_preserves_list_single_node_and_all_start_nodes(cycle_graph, source):
    normalized, output = invoke(nx.find_cycle, cycle_graph, source=source)
    assert normalized['source'] == source
    assert output['success'] is True
    assert {tuple(edge) for edge in output['result']} == {
        ('cycle:p', 'cycle:q'), ('cycle:q', 'cycle:r'), ('cycle:r', 'cycle:p')}


@pytest.mark.parametrize('source', [[], ['start:0']])
def test_cycle_search_does_not_expand_an_empty_or_acyclic_selection(cycle_graph, source):
    normalized, output = invoke(nx.find_cycle, cycle_graph, source=source)
    assert normalized['source'] == source
    assert output['success'] is False


@pytest.mark.parametrize('function', [nx.dijkstra_path, nx.dijkstra_path_length])
def test_weighted_shortest_path_arguments_and_results_are_unchanged(function):
    graph = nx.DiGraph()
    graph.add_weighted_edges_from([('source:0', 'target:1', 20),
                                  ('source:0', 'middle:2', 2),
                                  ('middle:2', 'target:1', 3)], weight='latency_ms')
    arguments = {'source': 'source:0', 'target': 'target:1', 'weight': 'latency_ms'}
    normalized, output = invoke(function, graph, **arguments)
    assert normalized == arguments
    assert output['success'] is True
    expected = ['source:0', 'middle:2', 'target:1'] if function is nx.dijkstra_path else 5
    assert output['result'] == expected


def test_pagerank_weights_and_numeric_arguments_are_unchanged():
    graph = nx.DiGraph()
    graph.add_weighted_edges_from([('a', 'b', 1), ('b', 'a', 10), ('b', 'c', 1)], weight='strength')
    normalized, output = invoke(nx.pagerank, graph, alpha='0.85', max_iter='200', weight='strength')
    assert normalized == {'alpha': 0.85, 'max_iter': 200, 'weight': 'strength'}
    assert output['success'] is True
    expected = nx.pagerank(graph, alpha=0.85, max_iter=200, weight='strength')
    assert output['result'] == pytest.approx(expected)
