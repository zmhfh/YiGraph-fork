"""Regression coverage for projections, endpoint aliases and field ownership."""

from unittest.mock import MagicMock

import pytest

from aag.computing_engine.graph_query.graph_query import Neo4jGraphClient
from aag.computing_engine.graph_query.parameters import normalize_query_parameters


SCHEMA = {
    'node_labels': {'Account': {'properties': ['node_key', 'account_id', 'region', 'balance']}},
    'relationship_types': {'TRANSFER': {'properties': ['amount', 'transaction_id']}},
}


def test_repeated_projection_columns_do_not_merge_relationship_records():
    rows = [{'from_node_key': 'a', 'to_node_key': 'b', 'rel_amount': 10},
            {'from_node_key': 'a', 'to_node_key': 'b', 'rel_amount': 10}]
    client = Neo4jGraphClient.__new__(Neo4jGraphClient)
    client.run = MagicMock(return_value=rows)
    actual = client.filter_relationships('TRANSFER', return_fields=[
        'from.node_key', 'from.node_key', 'to.node_key', 'rel.amount', 'rel.amount'])
    cypher = client.run.call_args[0][0]
    assert cypher.count('AS from_node_key') == 1
    assert cypher.count('AS rel_amount') == 1
    assert 'DISTINCT' not in cypher
    assert actual == rows and len(actual) == 2


def test_different_requested_output_aliases_remain_available():
    client = Neo4jGraphClient.__new__(Neo4jGraphClient)
    client.run = MagicMock(return_value=[])
    client.filter_relationships('TRANSFER', return_fields=['amount', 'rel.amount', 'from.node_key', 'to.node_key'])
    cypher = client.run.call_args[0][0]
    for alias in ('amount', 'rel_amount', 'from_node_key', 'to_node_key'):
        assert ' AS ' + alias in cypher


@pytest.mark.parametrize('prefix', ['to', 'b', 'neighbor', 'nbr'])
def test_neighbor_endpoint_aliases_refer_to_the_neighbor(prefix):
    args = normalize_query_parameters('neighbor_query', {
        'label': 'Account', 'key': 'node_key', 'value': 'a', 'rel_type': 'TRANSFER',
        'return_fields': ['from.node_key', prefix + '.account_id', 'rel.amount'],
    }, SCHEMA)
    assert args['return_fields'] == ['start.node_key', 'nbr.account_id', 'rel.amount']


def test_relationship_endpoint_aliases_keep_their_existing_scope():
    args = normalize_query_parameters('relationship_filter', {
        'rel_type': 'TRANSFER', 'return_fields': ['from.node_key', 'to.account_id', 'rel.amount'],
    }, SCHEMA)
    assert args['return_fields'] == ['from.node_key', 'to.account_id', 'rel.amount']


def test_endpoint_aliases_do_not_reinterpret_relationship_properties_as_node_properties():
    with pytest.raises(ValueError, match='Unknown .* property'):
        normalize_query_parameters('neighbor_query', {
            'label': 'Account', 'key': 'node_key', 'value': 'a', 'rel_type': 'TRANSFER',
            'return_fields': ['to.transaction_id'],
        }, SCHEMA)


@pytest.mark.parametrize('aggregate_type', ['SUM', 'AVG', 'MIN', 'MAX'])
def test_node_aggregation_rejects_relationship_only_fields(aggregate_type):
    with pytest.raises(ValueError, match='node aggregation property'):
        normalize_query_parameters('aggregation_query', {
            'aggregate_type': aggregate_type, 'node_label': 'Account',
            'group_by_property': 'node_key', 'aggregate_field': 'amount',
        }, SCHEMA)


def test_relationship_aggregation_rejects_node_only_fields():
    with pytest.raises(ValueError, match='relationship aggregation property'):
        normalize_query_parameters('aggregation_query', {
            'aggregate_type': 'SUM', 'node_label': 'Account', 'group_by_node': 'start',
            'rel_type': 'TRANSFER', 'aggregate_field': 'balance',
        }, SCHEMA)


def test_property_grouping_rejects_missing_node_properties():
    with pytest.raises(ValueError, match='node grouping property'):
        normalize_query_parameters('aggregation_query', {
            'aggregate_type': 'COUNT', 'node_label': 'Account', 'group_by_property': 'missing',
        }, SCHEMA)


@pytest.mark.parametrize('params', [
    {'aggregate_type': 'COUNT', 'node_label': 'Account', 'group_by_property': 'region'},
    {'aggregate_type': 'SUM', 'node_label': 'Account', 'group_by_property': 'region', 'aggregate_field': 'balance'},
    {'aggregate_type': 'SUM', 'node_label': 'Account', 'group_by_node': 'start',
     'rel_type': 'TRANSFER', 'aggregate_field': 'amount', 'direction': 'out', 'order_by': 'total'},
])
def test_valid_aggregation_modes_keep_their_parameters(params):
    args = normalize_query_parameters('aggregation_query', params, SCHEMA)
    for key, value in params.items():
        assert args[key] == value
