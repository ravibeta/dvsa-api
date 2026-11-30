# Knowledge graph from the DVSA search index

`index_to_graph.py` reads the frame documents in an Azure AI Search index
(schema: `core/azure/index_schema.py`) and builds a spatio-temporal knowledge
graph with `networkx`.

| Node | From index field |
| --- | --- |
| Account, Video | `account_id`, `video_id` (or the `<account>/images/<video>/` blob path) |
| Frame | `id`, `frame_number` (or `frame<N>` in `path`), `timestamp`, `caption` |
| Object | `objects` plus `description.objects` from Azure AI Vision |
| Concept | `tags`, `labels`, `description.tags` |
| Place | `location` |
| Cell | `geotags`, snapped to a lat/lon grid (default ~110 m) |

Relations: `HAS_VIDEO`, `HAS_FRAME`, `NEXT` (frame order), `CONTAINS`,
`DEPICTS`, `AT_PLACE`, `IN_CELL`, `ADJACENT` (neighbouring cells),
`CO_OCCURS` (objects in the same frame) and `REVISITS` (same cell seen
again by another flight or after a gap).

```bash
pip install networkx                      # + azure-search-documents for live mode
python examples/knowledge_graph/index_to_graph.py --demo --out out/kg
python examples/knowledge_graph/index_to_graph.py --index dvsa-index-s-2 \
    --account-id 2 --video-id 17 --object car --out out/kg
```

Outputs `dvsa_kg.graphml` (Gephi, yEd), `dvsa_kg.json` (node-link) and
`dvsa_kg.cypher` (Neo4j Browser, or Apache AGE on Azure Database for
PostgreSQL). `spatiotemporal_context(G, frame_ids)` returns a text block to
prepend to the chat agents' prompt for the frames search already retrieved.
