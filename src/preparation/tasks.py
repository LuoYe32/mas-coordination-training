"""Normalize task metadata. Only question is visible to the orchestrator."""

def task(row, corpus):
    if corpus == 'browsecomp-plus':
        qid, question = row['query_id'], row['query']
    else:
        qid, question = row['_id'], row['question']
    return dict(question_id=f'{corpus}:{qid}',question=question,ground_truth=row['answer'])
