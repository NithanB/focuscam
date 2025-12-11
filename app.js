(() => {
  const MARKDOWN_PATH = "focuscam_readme.md";
  const contentEl = document.getElementById("content");
  const tocEl = document.getElementById("toc");
  const lastLoadedEl = document.getElementById("last-loaded");
  const searchInput = document.getElementById("search-input");
  const clearSearchBtn = document.getElementById("clear-search");
  const searchCountEl = document.getElementById("search-count");
  const reloadBtn = document.getElementById("reload-btn");
  const menuToggle = document.getElementById("menu-toggle");
  const sidebar = document.getElementById("sidebar");
  const scrollTopBtn = document.getElementById("scroll-top");
  const scrollContainer = document.querySelector(".content-area");

  let observer;
  let tocLinkMap = new Map();
  let currentHighlights = [];

  marked.setOptions({
    breaks: true,
    mangle: false,
    headerIds: false,
  });

  init();

  function init() {
    if (menuToggle) {
      menuToggle.setAttribute("aria-expanded", "false");
    }
    loadMarkdown();
    attachEventListeners();
  }

  function attachEventListeners() {
    searchInput.addEventListener("input", (event) => {
      handleSearch(event.target.value.trim());
    });

    clearSearchBtn.addEventListener("click", () => {
      if (!searchInput.value) return;
      searchInput.value = "";
      handleSearch("");
      searchInput.focus();
    });

    reloadBtn.addEventListener("click", () => {
      loadMarkdown(true);
    });

    if (menuToggle) {
      menuToggle.addEventListener("click", () => {
        const expanded = sidebar.classList.toggle("open");
        menuToggle.setAttribute("aria-expanded", String(expanded));
      });
    }

    document.addEventListener("click", (event) => {
      if (
        sidebar.classList.contains("open") &&
        !sidebar.contains(event.target) &&
        event.target !== menuToggle
      ) {
        sidebar.classList.remove("open");
        menuToggle.setAttribute("aria-expanded", "false");
      }
    });

    if (scrollContainer) {
      scrollContainer.addEventListener("scroll", onScroll);
    } else {
      window.addEventListener("scroll", onScroll);
    }

    scrollTopBtn.addEventListener("click", () => {
      const target = scrollContainer || window;
      target.scrollTo({ top: 0, behavior: "smooth" });
    });
  }

  async function loadMarkdown(forceReload = false) {
    if (lastLoadedEl) {
      lastLoadedEl.textContent = "読込中...";
    }

    try {
      const cacheBuster = forceReload ? `?t=${Date.now()}` : "";
      const response = await fetch(`${MARKDOWN_PATH}${cacheBuster}`);
      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`);
      }
      const markdown = await response.text();
      renderMarkdown(markdown);
      if (lastLoadedEl) {
        const now = new Date();
        lastLoadedEl.textContent = `${now.toLocaleString("ja-JP")}`;
      }
    } catch (error) {
      displayError(
        `Markdown の読込に失敗しました: ${error.message}. ファイルの場所を確認してください。`
      );
    }
  }

  function renderMarkdown(markdown) {
    const rawHtml = marked.parse(markdown);
    const safeHtml = DOMPurify.sanitize(rawHtml, {
      ALLOWED_ATTR: ["href", "title", "target", "rel"],
    });
    contentEl.innerHTML = safeHtml;
    enhanceDocument();
  }

  function enhanceDocument() {
    structureDocument();
    generateHeadingAnchors();
    buildToc();
    setupScrollSpy();
    bindHeroQuickLinks();
    if (searchInput.value.trim()) {
      handleSearch(searchInput.value.trim());
    } else {
      clearHighlights();
      searchCountEl.textContent = "";
    }
  }

  function generateHeadingAnchors() {
    const headings = contentEl.querySelectorAll("h1, h2, h3");
    const slugCounts = {};

    headings.forEach((heading, index) => {
      const base = slugify(heading.textContent) || `section-${index + 1}`;
      const count = slugCounts[base] || 0;
      slugCounts[base] = count + 1;
      const slug = count ? `${base}-${count}` : base;
      heading.id = slug;
    });
  }

  function buildToc() {
    tocEl.innerHTML = "";
    tocLinkMap = new Map();

    const headings = contentEl.querySelectorAll("h1, h2, h3");
    const fragment = document.createDocumentFragment();

    headings.forEach((heading) => {
      const level = Number(heading.tagName.substring(1));
      const link = document.createElement("a");
      link.href = `#${heading.id}`;
      link.dataset.level = String(level);
      link.textContent = heading.textContent;
      link.addEventListener("click", (event) => {
        event.preventDefault();
        const target = document.getElementById(heading.id);
        if (target) {
          target.scrollIntoView({ behavior: "smooth", block: "start" });
          if (sidebar.classList.contains("open")) {
            sidebar.classList.remove("open");
            menuToggle.setAttribute("aria-expanded", "false");
          }
        }
      });
      fragment.appendChild(link);
      tocLinkMap.set(heading.id, link);
    });

    tocEl.appendChild(fragment);
  }

  function setupScrollSpy() {
    if (observer) {
      observer.disconnect();
    }

    const headings = contentEl.querySelectorAll("h1, h2, h3");
    if (!headings.length) {
      return;
    }

    observer = new IntersectionObserver(
      (entries) => {
        const visible = entries
          .filter((entry) => entry.isIntersecting)
          .sort((a, b) => a.target.offsetTop - b.target.offsetTop);

        const activeEntry =
          visible[0] ||
          entries.reduce((best, entry) => {
            if (!best || entry.intersectionRatio > best.intersectionRatio) {
              return entry;
            }
            return best;
          }, null);
        if (activeEntry) {
          setActiveHeading(activeEntry.target.id);
        }
      },
      {
        root: scrollContainer || null,
        rootMargin: "-20% 0px -70% 0px",
        threshold: [0, 0.2, 0.5, 1],
      }
    );

    headings.forEach((heading) => observer.observe(heading));

    const first = headings[0];
    if (first) {
      setActiveHeading(first.id);
    }
  }

  function setActiveHeading(id) {
    tocLinkMap.forEach((link) => link.classList.remove("active"));
    const link = tocLinkMap.get(id);
    if (link) {
      link.classList.add("active");
      ensureVisible(link);
    }
  }

  function ensureVisible(link) {
    const container = sidebar;
    if (!container) return;
    const rect = link.getBoundingClientRect();
    const containerRect = container.getBoundingClientRect();
    if (rect.top < containerRect.top + 16) {
      container.scrollBy({
        top: rect.top - containerRect.top - 16,
        behavior: "smooth",
      });
    } else if (rect.bottom > containerRect.bottom - 16) {
      container.scrollBy({
        top: rect.bottom - containerRect.bottom + 16,
        behavior: "smooth",
      });
    }
  }

  function handleSearch(term) {
    clearHighlights();
    if (!term) {
      searchCountEl.textContent = "";
      return;
    }

    const highlights = highlightMatches(contentEl, term);
    currentHighlights = highlights;
    const count = highlights.length;
    searchCountEl.textContent = count ? `${count}件ヒット` : "0件";
  }

  function highlightMatches(root, term) {
    const highlights = [];
    const regex = new RegExp(escapeRegExp(term), "gi");
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
      acceptNode(node) {
        if (!node.nodeValue.trim()) return NodeFilter.FILTER_REJECT;
        if (node.parentNode && node.parentNode.closest("code, pre, style, script")) {
          return NodeFilter.FILTER_REJECT;
        }
        return NodeFilter.FILTER_ACCEPT;
      },
    });

    let node;
    while ((node = walker.nextNode())) {
      const text = node.nodeValue;
      regex.lastIndex = 0;
      const matches = [...text.matchAll(regex)];
      if (!matches.length) {
        continue;
      }

      const fragment = document.createDocumentFragment();
      let lastIndex = 0;
      matches.forEach((match) => {
        const start = match.index;
        const end = start + match[0].length;
        if (start > lastIndex) {
          fragment.appendChild(document.createTextNode(text.slice(lastIndex, start)));
        }
        const mark = document.createElement("mark");
        mark.textContent = text.slice(start, end);
        fragment.appendChild(mark);
        highlights.push(mark);
        lastIndex = end;
      });
      if (lastIndex < text.length) {
        fragment.appendChild(document.createTextNode(text.slice(lastIndex)));
      }
      node.parentNode.replaceChild(fragment, node);
    }
    return highlights;
  }

  function clearHighlights() {
    if (!currentHighlights.length) {
      return;
    }
    currentHighlights.forEach((mark) => {
      const textNode = document.createTextNode(mark.textContent);
      mark.replaceWith(textNode);
    });
    currentHighlights = [];
  }

  function onScroll(event) {
    const target = event.target === document ? document.documentElement : event.target;
    const scrollTop = target.scrollTop || window.scrollY;
    if (scrollTop > 320) {
      scrollTopBtn.classList.add("visible");
    } else {
      scrollTopBtn.classList.remove("visible");
    }
  }

  function displayError(message) {
    contentEl.innerHTML = `<div class="error">${escapeHtml(message)}</div>`;
    tocEl.innerHTML = "";
  }

  function structureDocument() {
    buildHeroSection();
    wrapH2Sections();
    transformPipelineSection();
    transformFeatureSection();
    transformScoringSection();
    transformLibrariesSection();
    transformMvpSection();
    transformInitialTasksSection();
    transformFutureSection();
    transformSetupSection();
    decorateMiscSections();
  }

  function buildHeroSection() {
    const heading = contentEl.querySelector("h1");
    if (!heading) return;

    const subtitleBlock = heading.nextElementSibling?.tagName === "BLOCKQUOTE" ? heading.nextElementSibling : null;
    const subtitleText = subtitleBlock
      ? subtitleBlock.textContent.replace(/^目的[:：]?\s*/, "").trim()
      : "集中度推定システムの設計ナレッジベース";

    const hero = document.createElement("section");
    hero.className = "hero";
    hero.innerHTML = `
      <div class="hero-main">
        <p class="hero-label">FocusCam Project</p>
        <h1>${escapeHtml(heading.textContent.trim())}</h1>
        <p class="hero-lead">${escapeHtml(subtitleText)}</p>
        <div class="hero-actions">
          <button type="button" class="hero-link" data-section-link="システム概要（パイプライン）">パイプラインを見る</button>
          <button type="button" class="hero-link secondary" data-section-link="最小プロトタイプ（MVP）">MVP手順</button>
          <button type="button" class="hero-link tertiary" data-section-link="初期タスク（短期到達目標）">初期タスク</button>
        </div>
      </div>
      <div class="hero-side">
        <div class="hero-stat">
          <span class="stat-label">処理方式</span>
          <span class="stat-value">オンデバイス / リアルタイム</span>
        </div>
        <div class="hero-stat">
          <span class="stat-label">依存ハード</span>
          <span class="stat-value">内蔵Webカメラのみ</span>
        </div>
        <div class="hero-stat">
          <span class="stat-label">プライバシー</span>
          <span class="stat-value">映像保存なし</span>
        </div>
        <div class="hero-meta">
          <span class="meta-chip">#集中度推定</span>
          <span class="meta-chip">#MediaPipe</span>
          <span class="meta-chip">#Streamlit UI</span>
        </div>
      </div>
    `;

    heading.parentNode.insertBefore(hero, heading);
    heading.remove();
    if (subtitleBlock) {
      subtitleBlock.remove();
    }
  }

  function wrapH2Sections() {
    const headings = Array.from(contentEl.querySelectorAll("h2"));
    headings.forEach((heading) => {
      const wrapper = document.createElement("section");
      wrapper.className = "doc-section";
      wrapper.dataset.title = heading.textContent.trim();
      heading.parentNode.insertBefore(wrapper, heading);
      wrapper.appendChild(heading);

      let sibling = heading.nextSibling;
      while (sibling) {
        const next = sibling.nextSibling;
        if (sibling.nodeType === 1 && sibling.tagName === "H2") {
          break;
        }
        wrapper.appendChild(sibling);
        sibling = next;
      }
    });
  }

  function transformPipelineSection() {
    const section = findSection("システム概要（パイプライン）");
    if (!section) return;

    const list = section.querySelector("ol");
    if (!list) return;

    const items = Array.from(list.children).map((item, index) => {
      const titleEl = item.querySelector("strong");
      const title = titleEl ? titleEl.textContent.trim() : `ステップ${index + 1}`;
      const summaryParagraph = item.querySelector(":scope > p");
      const descriptionRaw = summaryParagraph ? summaryParagraph.textContent.trim() : "";
      const description = descriptionRaw
        .replace(title, "")
        .replace(/^[：:\s]+/, "")
        .trim();
      const details = Array.from(item.querySelectorAll(":scope > ul > li")).map((detail) =>
        detail.textContent.trim()
      );
      return {
        title,
        description,
        details,
      };
    });

    section.innerHTML = `
      <header class="section-header">
        <h2>システム概要（パイプライン）</h2>
        <p>Webカメラ入力から集中度スコアを導出するまでのワークフローを6つのステップで俯瞰できます。</p>
      </header>
      <div class="pipeline-grid">
        ${items
          .map(
            (item, index) => `
          <article class="pipeline-card">
            <span class="step-index">${String(index + 1).padStart(2, "0")}</span>
            <h3>${escapeHtml(item.title.replace(/[:：]\s*$/, ""))}</h3>
            ${
              item.description
                ? `<p class="pipeline-desc">${escapeHtml(item.description)}</p>`
                : ""
            }
            ${
              item.details.length
                ? `<ul class="pipeline-list">
              ${item.details.map((detail) => `<li>${escapeHtml(detail)}</li>`).join("")}
            </ul>`
                : ""
            }
          </article>
        `
          )
          .join("")}
      </div>
    `;
  }

  function transformFeatureSection() {
    const section = findSection("主要な特徴量（時系列）");
    if (!section) return;

    const items = Array.from(section.querySelectorAll("ul > li")).map((item) => {
      const strong = item.querySelector("strong");
      const title = strong ? strong.textContent.trim() : item.textContent.split(/[:：]/)[0].trim();
      const description = item.textContent
        .replace(title, "")
        .replace(/^[:：]\s*/, "")
        .trim();
      return {
        title,
        description,
      };
    });

    section.innerHTML = `
      <header class="section-header">
        <h2>主要な特徴量（時系列）</h2>
        <p>集中度推定に寄与する生体シグナルと行動指標をカテゴリ別に整理しました。</p>
      </header>
      <div class="feature-grid">
        ${items
          .map(
            (item) => `
          <article class="feature-card">
            <h3>${escapeHtml(item.title)}</h3>
            <p>${escapeHtml(item.description)}</p>
          </article>
        `
          )
          .join("")}
      </div>
    `;
  }

  function transformScoringSection() {
    const section = findSection("スコアリング設計");
    if (!section) return;

    const subsections = Array.from(section.querySelectorAll("h3")).map((heading) => {
      const nodes = [];
      let cursor = heading.nextSibling;
      while (cursor) {
        if (cursor.nodeType === 1 && cursor.tagName === "H3") {
          break;
        }
        const next = cursor.nextSibling;
        nodes.push(cursor);
        cursor = next;
      }
      return { heading, nodes };
    });

    if (!subsections.length) return;

    const tabs = document.createElement("div");
    tabs.className = "tabbed-section";

    const buttonRow = document.createElement("div");
    buttonRow.className = "tab-buttons";

    const panels = document.createElement("div");
    panels.className = "tab-panels";

    subsections.forEach(({ heading, nodes }, index) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "tab-button";
      button.dataset.tab = String(index);
      button.textContent = heading.textContent.trim();
      if (index === 0) button.classList.add("active");
      buttonRow.appendChild(button);

      const panel = document.createElement("div");
      panel.className = "tab-panel";
      if (index === 0) panel.classList.add("active");

      const panelHeading = document.createElement("h3");
      panelHeading.textContent = heading.textContent.trim();
      panel.appendChild(panelHeading);

      nodes.forEach((node) => panel.appendChild(node));

      panels.appendChild(panel);
      heading.remove();
    });

    tabs.appendChild(buttonRow);
    tabs.appendChild(panels);

    section.innerHTML = `
      <header class="section-header">
        <h2>スコアリング設計</h2>
        <p>ルールベースから学習モデルへの発展ロードマップと、重み最適化のポイントを比較できます。</p>
      </header>
    `;
    section.appendChild(tabs);

    section.addEventListener("click", (event) => {
      const target = event.target;
      if (!(target instanceof HTMLElement)) return;
      if (!target.classList.contains("tab-button")) return;

      const tabId = target.dataset.tab;
      if (!tabId) return;

      section
        .querySelectorAll(".tab-button")
        .forEach((btn) => btn.classList.toggle("active", btn.dataset.tab === tabId));
      section
        .querySelectorAll(".tab-panel")
        .forEach((panel, index) => panel.classList.toggle("active", String(index) === tabId));
    });
  }

  function transformLibrariesSection() {
    const section = findSection("推奨ライブラリ");
    if (!section) return;

    const items = Array.from(section.querySelectorAll("ul > li")).map((item) => {
      const strong = item.querySelector("strong");
      const category = strong ? strong.textContent.trim() : item.textContent.split(/[:：]/)[0].trim();
      const body = item.textContent
        .replace(category, "")
        .replace(/^[:：]\s*/, "")
        .trim();
      return { category, body };
    });

    section.innerHTML = `
      <header class="section-header">
        <h2>推奨ライブラリ</h2>
        <p>各処理フェーズで採用しやすい主要ライブラリをカテゴリ別にまとめました。</p>
      </header>
      <div class="library-grid">
        ${items
          .map(
            (item) => `
          <article class="library-card">
            <h3>${escapeHtml(item.category)}</h3>
            <p>${escapeHtml(item.body)}</p>
          </article>
        `
          )
          .join("")}
      </div>
    `;
  }

  function transformMvpSection() {
    const section = findSection("最小プロトタイプ（MVP）");
    if (!section) return;

    const items = Array.from(section.querySelectorAll("ul > li")).map((item) =>
      item.textContent.trim()
    );

    const noteBlock = section.querySelector("blockquote");
    const noteHtml = noteBlock ? noteBlock.innerHTML : "";
    if (noteBlock) {
      noteBlock.remove();
    }

    const codeBlock = section.querySelector("pre");
    const codeHtml = codeBlock ? codeBlock.outerHTML : "";
    if (codeBlock) {
      codeBlock.remove();
    }

    section.innerHTML = `
      <header class="section-header">
        <h2>最小プロトタイプ（MVP）</h2>
        <p>最速で集中度推定を体験するための構成要素と実装スケルトンです。</p>
      </header>
      <div class="mvp-grid">
        ${items
          .map(
            (text, idx) => `
          <article class="mvp-card">
            <span class="badge">M${idx + 1}</span>
            <p>${escapeHtml(text)}</p>
          </article>
        `
          )
          .join("")}
      </div>
      <div class="code-block">
        <h3>デモコード例</h3>
        ${codeHtml}
      </div>
      ${
        noteHtml
          ? `<div class="note-block">
              ${noteHtml}
            </div>`
          : ""
      }
    `;
  }

  function transformInitialTasksSection() {
    const section = findSection("初期タスク（短期到達目標）");
    if (!section) return;

    const items = Array.from(section.querySelectorAll("ol > li")).map((item) =>
      item.textContent.trim()
    );

    const statusPresets = [
      { label: "実装中", state: "progress" },
      { label: "レビュー待ち", state: "pending" },
      { label: "計画中", state: "todo" },
      { label: "計画中", state: "todo" },
    ];

    section.innerHTML = `
      <header class="section-header">
        <h2>初期タスク（短期到達目標）</h2>
        <p>最初の2週間で完了したいチェックリスト。完了状況をチームで共有できます。</p>
      </header>
      <div class="task-board">
        ${items
          .map((item, index) => {
            const preset = statusPresets[index] || statusPresets[statusPresets.length - 1];
            return `
          <article class="task-card">
            <span class="badge">${index + 1}</span>
            <p>${escapeHtml(item)}</p>
            <div class="task-status ${preset.state}">
              <span class="status-dot"></span>
              <span>${preset.label}</span>
            </div>
          </article>
        `;
          })
          .join("")}
      </div>
    `;
  }

  function transformFutureSection() {
    const section = findSection("将来拡張");
    if (!section) return;

    const items = Array.from(section.querySelectorAll("ul > li")).map((item) =>
      item.textContent.trim()
    );

    section.innerHTML = `
      <header class="section-header">
        <h2>将来拡張</h2>
        <p>FocusCamのロードマップ候補。優先度付けしてスプリントに落とし込みましょう。</p>
      </header>
      <div class="chip-list">
        ${items.map((item) => `<span class="chip">${escapeHtml(item)}</span>`).join("")}
      </div>
    `;
  }

  function transformSetupSection() {
    const section = findSection("セットアップ & 実行");
    if (!section) return;

    const requirementText = section.querySelector("p")?.textContent.trim() || "Python 3.10+ 推奨";
    const commands = Array.from(section.querySelectorAll("pre code")).map((code) =>
      code.textContent.trim()
    );
    const tips = Array.from(section.querySelectorAll("li")).map((li) => li.textContent.trim());

    section.innerHTML = `
      <header class="section-header">
        <h2>セットアップ & 実行</h2>
        <p>${escapeHtml(requirementText)}</p>
      </header>
      <div class="setup-cards">
        <article class="setup-card">
          <h3>依存パッケージのインストール</h3>
          <pre><code>${escapeHtml(commands[0] || "pip install ...")}</code></pre>
        </article>
        <article class="setup-card">
          <h3>アプリケーションの起動</h3>
          <pre><code>${escapeHtml(commands[1] || "python app.py")}</code></pre>
        </article>
        ${
          tips.length
            ? `<article class="setup-card tips">
                <h3>運用メモ</h3>
                <ul>
                  ${tips.map((tip) => `<li>${escapeHtml(tip)}</li>`).join("")}
                </ul>
              </article>`
            : ""
        }
      </div>
    `;
  }

  function decorateMiscSections() {
    const sections = Array.from(contentEl.querySelectorAll("section.doc-section"));
    sections.forEach((section) => {
      if (section.querySelector(".section-header")) {
        return;
      }
      const title = section.dataset.title;
      if (!title) return;

      const heading = section.querySelector("h2");
      if (heading) {
        heading.classList.add("visually-hidden", "anchor-heading");
      }

      const wrapper = document.createElement("details");
      wrapper.className = "collapsible-section";
      wrapper.open = true;

      const summary = document.createElement("summary");
      summary.textContent = title;
      wrapper.appendChild(summary);

      const content = document.createElement("div");
      content.className = "collapsible-body";

      const childNodes = Array.from(section.childNodes);
      childNodes.forEach((node) => {
        content.appendChild(node);
      });

      wrapper.appendChild(content);
      section.innerHTML = "";
      if (heading) {
        section.appendChild(heading);
      }
      section.appendChild(wrapper);
    });
  }

  function findSection(title) {
    return Array.from(contentEl.querySelectorAll("section.doc-section")).find(
      (section) => section.dataset.title === title
    );
  }

  function bindHeroQuickLinks() {
    const buttons = contentEl.querySelectorAll("[data-section-link]");
    buttons.forEach((button) => {
      button.addEventListener("click", () => {
        const sectionTitle = button.getAttribute("data-section-link");
        if (!sectionTitle) return;
        const heading = Array.from(contentEl.querySelectorAll("h2")).find(
          (h2) => h2.textContent.trim() === sectionTitle
        );
        if (!heading) return;
        heading.scrollIntoView({ behavior: "smooth", block: "start" });
      });
    });
  }

  function slugify(str) {
    return str
      .trim()
      .toLowerCase()
      .replace(/\s+/g, "-")
      .replace(/[^\w\-ぁ-んァ-ン一-龯]/g, "")
      .replace(/-+/g, "-");
  }

  function escapeRegExp(str) {
    return str.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  }

  function escapeHtml(str) {
    const div = document.createElement("div");
    div.textContent = str;
    return div.innerHTML;
  }
})();
