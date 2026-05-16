from huggingface_hub import HfApi
api = HfApi()
for repo in ['arcinstitute/evo2_7b','arcinstitute/evo2_20b','arcinstitute/evo2_7b_base']:
    print(f'REPO {repo}')
    try:
        info = api.model_info(repo, files_metadata=True)
    except Exception as e:
        print('ERROR', type(e).__name__, e)
        continue
    total = 0
    for s in info.siblings:
        size = getattr(s, 'size', None) or 0
        total += size
        print(f'{s.rfilename}\t{size}')
    print('TOTAL', total)
