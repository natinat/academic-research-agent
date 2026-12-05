"""Checks for the closed-object subset used by our structured responses."""


def assert_closed_schema(schema):
    def check(node):
        if isinstance(node, dict):
            if node.get('type') == 'object':
                assert node.get('additionalProperties') is False, node
                assert set(node.get('required', [])) == set(node.get('properties', {})), node
            if '$ref' in node:
                target = schema
                assert node['$ref'].startswith('#/')
                for component in node['$ref'][2:].split('/'):
                    target = target[component]
            for value in node.values():
                check(value)
        elif isinstance(node, list):
            for value in node:
                check(value)
    check(schema)
