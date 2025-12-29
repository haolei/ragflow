
import asyncio
import logging
import json
import re
import pandas as pd
from typing import Callable, Any
from dataclasses import dataclass
import dask_cudf
from api.db.services.task_service import has_canceled
from common.exceptions import TaskCanceledException
from common.connection_utils import timeout
from graphrag.general.community_reports_extractor import CommunityReportsExtractor, CommunityReportsResult
from graphrag.general.leiden import add_community_info2graph
from graphrag.utils import perform_variable_replacements, dict_has_keys_with_types, chat_limiter
from common.token_utils import num_tokens_from_string

class CuGraphCommunityReportsExtractor(CommunityReportsExtractor):
    """
    Distributed version of CommunityReportsExtractor for cuGraph/Dask.
    
    Avoids loading the entire graph into local memory (NetworkX).
    Instead, filters distributed DataFrames (dask_cudf) for each community.
    """

    async def __call__(
        self, 
        communities: dict[str, dict[str, list]], 
        nodes_ddf: dask_cudf.DataFrame, 
        edges_ddf: dask_cudf.DataFrame,
        callback: Callable | None = None, 
        task_id: str = ""
    ):
        """
        Args:
            communities: Dictionary of communities (from Leiden).
            nodes_ddf: Distributed nodes dataframe (columns: id, description, source_id, etc.)
            edges_ddf: Distributed edges dataframe (columns: source, target, description, etc.)
            callback: Progress callback.
            task_id: Task ID for cancellation check.
        """
        # Count total communities
        total = sum([len(comm.items()) for _, comm in communities.items()])
        
        res_str = []
        res_dict = []
        over, token_count = 0, 0
        
        # We probably can't easily add_community_info2graph on the distributed graph 
        # in the same way, or we skip it effectively since we don't return G.
        
        @timeout(120)
        async def extract_community_report(community):
            nonlocal res_str, res_dict, over, token_count
            if task_id and has_canceled(task_id):
                logging.info(f"Task {task_id} cancelled during community report extraction.")
                raise TaskCanceledException(f"Task {task_id} was cancelled")

            cm_id, cm = community
            weight = cm["weight"]
            ents = cm["nodes"] # list of node IDs
            
            if len(ents) < 2:
                return

            # 1. Fetch Node Data (Distributed Filter)
            # We need 'id' (or index) and 'description'
            # nodes_ddf is dask_cudf. 
            # We use isin() locally? ents is a python list.
            try:
                # Use .compute() to bring just this community's data to local Pandas
                # Assuming 'id' is the column name for node identifier
                
                # Check column names if possible or assume standard 'id'
                # In tasks.py: "id"
                
                # Filter nodes
                subset_nodes = nodes_ddf[nodes_ddf['id'].isin(ents)]
                # Select only needed columns to reduce transfer
                if 'description' in subset_nodes.columns:
                     subset_nodes = subset_nodes[['id', 'description']]
                
                local_nodes_df = subset_nodes.compute().to_pandas()
                
                # Prepare ent_list
                # [{"entity": ent, "description": "..."}]
                # Note: local_nodes_df might be missing some nodes if inconsistent?
                
                ent_list = []
                # Create a map for quick lookup
                desc_map = local_nodes_df.set_index('id')['description'].to_dict()
                
                for ent in ents:
                    # Depending on types (int vs str), lookups might fail if mixed.
                    # Ensure string or matching types.
                    # In tasks.py graph construction: nid = str(data.get("id"))
                    # So extraction expects strings?
                    # The prompt expects entity name.
                    desc = desc_map.get(ent, "")
                    if desc is None: desc = "" # handle NaN
                    ent_list.append({"entity": ent, "description": desc})
                
                ent_df = pd.DataFrame(ent_list)

                # 2. Fetch Edge Data
                # Source and Target must be in ents
                subset_edges = edges_ddf[
                    (edges_ddf['source'].isin(ents)) & 
                    (edges_ddf['target'].isin(ents))
                ]
                
                if 'description' in subset_edges.columns:
                    subset_edges = subset_edges[['source', 'target', 'description']]
                
                local_edges_df = subset_edges.compute().to_pandas()
                
                # Limit edges to 10000 like original?
                if len(local_edges_df) > 10000:
                    local_edges_df = local_edges_df.head(10000)
                
                rela_list = local_edges_df.to_dict('records')
                # Format: source, target, description (already in df)
                rela_df = pd.DataFrame(rela_list)

            except Exception as e:
                logging.error(f"Error fetching data for community {cm_id}: {e}")
                return

            prompt_variables = {
                "entity_df": ent_df.to_csv(index_label="id"),
                "relation_df": rela_df.to_csv(index_label="id")
            }
            
            text = perform_variable_replacements(self._extraction_prompt, variables=prompt_variables)
            
            async with chat_limiter:
                try:
                    # Using 180s timeout from original logic
                    timeout_val = 180 
                    response = await asyncio.wait_for(
                        asyncio.to_thread(self._chat, text, [{"role": "user", "content": "Output:"}], {}, task_id),
                        timeout=timeout_val
                    )
                except asyncio.TimeoutError:
                    logging.warning("extract_community_report._chat timeout, skipping...")
                    return
                except Exception as e:
                    logging.error(f"extract_community_report._chat failed: {e}")
                    return

            token_count += num_tokens_from_string(text + response)
            
            # Clean response
            response = re.sub(r"^[^\{]*", "", response)
            response = re.sub(r"[^\}]*$", "", response)
            response = re.sub(r"\{\{", "{", response)
            response = re.sub(r"\}\}", "}", response)
            
            try:
                parsed_response = json.loads(response)
            except json.JSONDecodeError as e:
                logging.error(f"Failed to parse JSON response: {e}")
                return

            if not dict_has_keys_with_types(parsed_response, [
                        ("title", str),
                        ("summary", str),
                        ("findings", list),
                        ("rating", float),
                        ("rating_explanation", str),
                    ]):
                return
            
            parsed_response["weight"] = weight
            parsed_response["entities"] = ents
            
            # We skip add_community_info2graph as we don't maintain a local graph object to return
            # Original code: add_community_info2graph(graph, ents, response["title"])
            
            res_str.append(self._get_text_output(parsed_response))
            res_dict.append(parsed_response)
            
            over += 1
            if callback:
                callback(msg=f"Communities: {over}/{total}, used tokens: {token_count}")

            # End of inner function

        st = asyncio.get_running_loop().time()
        tasks = []
        for level, comm in communities.items():
            logging.info(f"Level {level}: Community: {len(comm.keys())}")
            for community in comm.items():
                if task_id and has_canceled(task_id):
                    logging.info(f"Task {task_id} cancelled before community processing.")
                    raise TaskCanceledException(f"Task {task_id} was cancelled")
                tasks.append(asyncio.create_task(extract_community_report(community)))
        
        try:
            await asyncio.gather(*tasks, return_exceptions=False)
        except Exception as e:
            logging.error(f"Error in community processing: {e}")
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
            
        if callback:
            callback(msg=f"Community reports done in {asyncio.get_running_loop().time() - st:.2f}s, used tokens: {token_count}")

        return CommunityReportsResult(
            structured_output=res_dict,
            output=res_str,
        )
