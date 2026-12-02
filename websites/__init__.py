# Claude Opus 5.5, effort 40.
'''Exporting notebooks as HTML pages whose figures are live tsncd figures.

    export_notebook_page                    the command line, for one notebook or many
    processing/export_stages                the ordered stages from a notebook to its
                                            page, each a function of a `PageState`
    processing/execute_for_website          a notebook executed under
                                            `DiagramMode.WEBSITE`
    processing/read_notebook_cells          the cells and outputs of an executed
                                            notebook, quantity tables among them
    processing/render_markdown              markdown parsed with its equations, its
                                            headings and their link buttons
    processing/number_equations             the tagged display equations numbered,
                                            and the links naming them rewritten
    processing/typeset_equations            every equation typeset by one run of KaTeX
    processing/render_cells                 every cell and output written as HTML
    processing/write_notebook_page          the page, with its header and contents
    processing/notebook_page_head.js        the theme and units the page opens in
    processing/notebook_page_controls.js    the header, the contents and the links
    processing/notebook_page_figures.js     the frames built in the browser
    processing/notebook_page.css            the light and dark themes of the page
    validate_websites                       the checks

`obsidian/05-backends/Exporting Notebooks as Websites.md` states the page and how its
frames behave. `notebooks/website/WebsiteDisplay.md` states a different thing, the one
page per model written for the lab website.
'''
