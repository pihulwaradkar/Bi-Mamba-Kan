DASHBOARD_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>ECG Research Supplement: Mamba-based Clinical Diagnostics</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
    <style>
        :root {
            --primary: #0f172a;
            --accent: #2563eb;
            --accent-soft: #eff6ff;
            --success: #10b981;
            --text-main: #1e293b;
            --text-muted: #64748b;
            --bg-body: #f8fafc;
            --border: #e2e8f0;
            --shadow: 0 4px 6px -1px rgb(0 0 0 / 0.1);
        }

        * { margin: 0; padding: 0; box-sizing: border-box; }

        body {
            font-family: 'Outfit', sans-serif;
            background-color: var(--bg-body);
            color: var(--text-main);
            line-height: 1.6;
        }

        /* Header / Hero Section */
        .hero {
            background: #ffffff;
            border-bottom: 2px solid var(--border);
            padding: 4rem 2rem;
            text-align: center;
        }

        .hero h1 {
            font-size: 2.5rem;
            font-weight: 800;
            color: var(--primary);
            letter-spacing: -0.05em;
            margin-bottom: 1rem;
        }

        .hero p {
            max-width: 800px;
            margin: 0 auto;
            color: var(--text-muted);
            font-size: 1.125rem;
        }

        /* Navigation (Jump to Dataset) */
        .nav-bar {
            background: rgba(255, 255, 255, 0.9);
            backdrop-filter: blur(12px);
            border-bottom: 1px solid var(--border);
            position: sticky;
            top: 0;
            z-index: 100;
            padding: 1rem;
            display: flex;
            justify-content: center;
            gap: 1rem;
            flex-wrap: wrap;
        }

        .nav-link {
            text-decoration: none;
            color: var(--text-main);
            font-size: 0.875rem;
            font-weight: 600;
            padding: 0.5rem 1rem;
            border-radius: 2rem;
            transition: all 0.2s;
            border: 1px solid var(--border);
        }

        .nav-link:hover {
            background: var(--accent-soft);
            color: var(--accent);
            border-color: var(--accent);
        }

        /* Content Sections */
        .dataset-section {
            max-width: 1200px;
            margin: 4rem auto;
            padding: 0 2rem;
        }

        .dataset-header {
            margin-bottom: 3rem;
            border-left: 6px solid var(--accent);
            padding-left: 2rem;
        }

        .dataset-header h2 {
            font-size: 2rem;
            font-weight: 800;
            color: var(--primary);
        }

        .dataset-header p {
            color: var(--text-muted);
            font-weight: 500;
        }

        /* Evidence Card Styling */
        .evidence-card {
            background: #ffffff;
            border: 1px solid var(--border);
            border-radius: 2rem;
            box-shadow: var(--shadow);
            margin-bottom: 5rem;
            overflow: hidden;
        }

        .card-id-strip {
            background: #f1f5f9;
            padding: 1rem 2.5rem;
            border-bottom: 1px solid var(--border);
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        .card-id-strip span {
            font-family: 'JetBrains Mono', monospace;
            font-weight: 700;
            color: var(--primary);
            font-size: 1rem;
        }

        .card-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 2.5rem;
            padding: 3rem;
        }

        @media (max-width: 1024px) {
            .card-grid { grid-template-columns: 1fr; }
        }

        /* Sub-sections (The 3 Layers) */
        .evidence-module {
            background: #ffffff;
            border-radius: 1.5rem;
            padding: 0;
        }

        .module-header {
            font-size: 0.875rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--accent);
            margin-bottom: 1.5rem;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }

        .module-header span { font-size: 1.25rem; }

        /* Performance Layer */
        .perf-box {
            background: #f8fafc;
            border-radius: 1.25rem;
            padding: 2rem;
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 1.5rem;
        }

        .perf-item { text-align: center; }
        .perf-label { font-size: 0.75rem; font-weight: 700; color: var(--text-muted); text-transform: uppercase; margin-bottom: 0.25rem; }
        .perf-value { font-size: 2.5rem; font-weight: 800; color: var(--primary); }
        .f1-value { color: var(--success); }

        /* UMAP Layer */
        .umap-box {
            border: 1px solid var(--border);
            border-radius: 1.25rem;
            overflow: hidden;
            aspect-ratio: 16/10;
        }

        .umap-box img {
            width: 100%;
            height: 100%;
            object-fit: contain;
            cursor: zoom-in;
        }

        /* Heatmap Layer */
        .heatmap-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(320px, 1fr));
            gap: 1rem;
            margin-top: 1rem;
        }

        .heatmap-item {
            border: 1px solid var(--border);
            border-radius: 1rem;
            overflow: hidden;
            background: #fff;
        }

        .heatmap-item img {
            width: 100%;
            height: auto;
            display: block;
        }

        .heatmap-label {
            padding: 0.5rem 1rem;
            font-size: 0.75rem;
            font-weight: 600;
            background: #f8fafc;
            border-top: 1px solid var(--border);
        }

        footer {
            padding: 6rem 2rem;
            text-align: center;
            background: #ffffff;
            border-top: 2px solid var(--border);
            color: var(--text-muted);
        }
    </style>
</head>
<body>
    <div class="hero">
        <h1>ECG Research Evidence Dashboard</h1>
        <p>A comprehensive archival report of all experiment outputs, including model performance, high-dimensional feature visualizations, and clinical explainability evidence.</p>
    </div>

    <nav class="nav-bar">
        {{ navigation_links }}
    </nav>

    <main>
        {{ evidence_content }}
    </main>

    <footer>
        <p>&copy; 2026 Deep Cardiac Informatics Group</p>
        <p style="font-size: 0.75rem; margin-top: 0.5rem;">Automated Supplement for Research Publication & Thesis Evidence</p>
    </footer>

    <script>
        // Smooth scrolling for navigation
        document.querySelectorAll('a[href^="#"]').forEach(anchor => {
            anchor.addEventListener('click', function (e) {
                e.preventDefault();
                document.querySelector(this.getAttribute('href')).scrollIntoView({
                    behavior: 'smooth',
                    block: 'start'
                });
            });
        });
    </script>
</body>
</html>
"""
