"""dega-multiverse adapter: {{name}}."""

import dmv_helper

ctx = dmv_helper.start()
adata = ctx.load_input()  # counts in X, µm coordinates in obsm["spatial"]


def run_one(analysis):
    p = analysis.params  # resolved parameters, including seed and n_labels

    # embedding = ctx.cached(analysis, "embed", lambda: embed(adata, p))

    def cluster(value):
        # value: the n_labels target ("exact"), the search parameter ("search"),
        # or the search parameter's own value / None ("native")
        raise NotImplementedError("return one label per element, in input order")

    labels, info = ctx.search_n_labels(analysis, cluster)
    ctx.write_labels(analysis, labels, info=info)


raise SystemExit(ctx.run(run_one))
