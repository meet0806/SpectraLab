"""Local Model Context Protocol server. No remote data access or file arguments."""
import json
from mcp.server.fastmcp import FastMCP
from compute import catalog, compare, WORKERS

server = FastMCP("SpectraLab")


@server.resource("spectra://dataset/catalog")
def dataset_resource() -> str:
    """Feature names, class sizes, data provenance and checksum."""
    return json.dumps(catalog())


@server.tool()
def compare_groups(feature: str, draws: int, seed: int) -> dict:
    """Compare a mean image measurement across the two original WDBC labels."""
    return compare(feature, draws, seed, WORKERS)


@server.prompt()
def select_measurement() -> str:
    return ("Choose exactly one mean image measurement from the catalog for a descriptive group comparison. "
            "If the request is ambiguous, asks for diagnosis, or is outside scope, select unsupported. "
            "Do not calculate numbers or provide medical advice.")


if __name__ == "__main__":
    server.run(transport="stdio")
