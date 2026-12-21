"""The site's look and its newer pages (Dec 2026 redesign): colors, type, the page frame (top bar, search,
status strip, phone tab bar), and the Games board, team pages, Matchup and Playoff pages.
cfb_site.py builds every page with these pieces; the older pages (Lines & flags, Teams list, Results,
How it works, Model 2.0) keep their own content inside the same frame."""
import cfb_config as C

FONTS = ('<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
         '<link href="https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600;700&family=Barlow+Condensed:wght@500;600;700'
         '&family=Newsreader:opsz,wght@6..72,500;6..72,600;6..72,700&display=swap" rel="stylesheet">')

# Colors: navigation midnight navy, soft-white background, white cards, burnt-orange accent,
# deep emerald for good, crimson for bad; a matching dark theme follows the device or the toggle.
TOKENS = r""":root{color-scheme:light;
--nav:#101F32;--nav2:#162a42;--navtext:#EEF2F7;--navmuted:#A9B7C9;--navline:#26405F;
--bg:#F4F5F5;--card:#FFFFFF;--soft:#EEF1F3;--text:#172336;--muted:#4C5A6F;--faint:#617086;--line:#DCE1E6;--line2:#C9D0D8;
--acc:#AE490D;--acc2:#8F3B0A;--accbg:#F8E8DE;--good:#006D60;--goodbg:#DCEFEA;--bad:#B42336;--badbg:#F9E1E4;--warn:#8A5A00;--warnbg:#FBEFD2;
--turf:#AE490D;--flagc:#8A5A00;--red:#B42336;--series:#AE490D;--series2:#101F32;--zone:rgba(174,73,13,.18);--hash:rgba(23,35,54,.14);--goal:rgba(23,35,54,.55);--swring:rgba(23,35,54,.16);
--shadow:0 1px 2px rgba(16,31,50,.06),0 2px 8px rgba(16,31,50,.04);
--serif:"Newsreader",Georgia,"Times New Roman",serif;--disp:"Barlow Condensed","Arial Narrow",Barlow,sans-serif;--ui:Barlow,-apple-system,"Segoe UI",Roboto,sans-serif}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){color-scheme:dark;
--nav:#0A1422;--nav2:#0F1C2E;--navline:#22364F;
--bg:#0E1826;--card:#152234;--soft:#1B2A3F;--text:#E8EDF4;--muted:#A6B3C4;--faint:#8D9BAF;--line:#25364C;--line2:#33465F;
--acc:#F08A4B;--acc2:#F6A374;--accbg:rgba(240,138,75,.15);--good:#43C6AF;--goodbg:rgba(67,198,175,.14);--bad:#F27583;--badbg:rgba(242,117,131,.15);--warn:#EBBD52;--warnbg:rgba(235,189,82,.14);
--turf:#F08A4B;--flagc:#EBBD52;--red:#F27583;--series:#F08A4B;--series2:#A6B3C4;--zone:rgba(240,138,75,.25);--hash:rgba(232,237,244,.13);--goal:rgba(232,237,244,.7);--swring:rgba(232,237,244,.28);
--shadow:none}}
:root[data-theme=dark]{color-scheme:dark;
--nav:#0A1422;--nav2:#0F1C2E;--navline:#22364F;
--bg:#0E1826;--card:#152234;--soft:#1B2A3F;--text:#E8EDF4;--muted:#A6B3C4;--faint:#8D9BAF;--line:#25364C;--line2:#33465F;
--acc:#F08A4B;--acc2:#F6A374;--accbg:rgba(240,138,75,.15);--good:#43C6AF;--goodbg:rgba(67,198,175,.14);--bad:#F27583;--badbg:rgba(242,117,131,.15);--warn:#EBBD52;--warnbg:rgba(235,189,82,.14);
--turf:#F08A4B;--flagc:#EBBD52;--red:#F27583;--series:#F08A4B;--series2:#A6B3C4;--zone:rgba(240,138,75,.25);--hash:rgba(232,237,244,.13);--goal:rgba(232,237,244,.7);--swring:rgba(232,237,244,.28);
--shadow:none}

/* dark navy and black team colors need an outline on dark cards */
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bdgring:rgba(255,255,255,.28)}}
:root[data-theme=dark]{--bdgring:rgba(255,255,255,.28)}
"""
LEGACY_CSS = r"""*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--text);font:15px/1.5 var(--ui);font-feature-settings:"tnum" 1;-webkit-font-smoothing:antialiased}
a{color:inherit}
:focus-visible{outline:2px solid var(--acc);outline-offset:2px}
@media (prefers-reduced-motion:reduce){*{scroll-behavior:auto!important;transition:none!important;animation:none!important}}
.skip{position:absolute;left:-999px;top:8px;background:var(--acc);color:var(--bg);padding:8px 12px;border-radius:6px;z-index:30;font-weight:600}.skip:focus{left:16px}

/* Page */
.wrap{max-width:1180px;margin:0 auto;padding:24px 20px 72px}
@media (max-width:760px){.wrap{padding:18px 16px 56px}}
.phead{margin:4px 0 20px}
h1{font:600 38px/1.05 var(--disp);letter-spacing:-.005em;margin:0}
@media (max-width:760px){h1{font-size:31px}}
h2{font:600 26px/1.15 var(--disp);margin:44px 0 10px}
h3{font-size:16px;font-weight:600;margin:0 0 8px}
h4{font-size:14px;font-weight:600;margin:0 0 6px}
.sub{color:var(--muted);font-size:14px}
.phead .sub{margin-top:6px;font-size:14px}
.method{font:500 14px var(--ui);color:var(--faint);margin-left:10px;white-space:nowrap}
p{max-width:78ch}
.note{font-size:13px;color:var(--muted);margin-top:40px;padding-top:14px;border-top:1px solid var(--line);max-width:none}
.when{font-size:13px;color:var(--faint)}
.muted{color:var(--faint)}.nw{white-space:nowrap}
.up{color:var(--good)}.down{color:var(--bad)}.flag{color:var(--bad);font-weight:600}
.home{font-weight:600}
a.lnk{color:var(--acc);text-decoration:none;font-weight:500;font-size:14px}a.lnk:hover{text-decoration:underline}
.banner{background:var(--warnbg);color:var(--warn);border-radius:10px;padding:10px 14px;margin:0 0 16px;font-size:14px}
.hide-sm{}.show-sm{display:none}.sm-inline{display:none}
@media (max-width:760px){.hide-sm{display:none!important}.show-sm{display:block}.sm-inline{display:inline}}

/* Team color bar */
.sw{display:inline-block;width:4px;height:15px;border-radius:2px;background:var(--c,var(--line));vertical-align:-2px;margin-right:7px;box-shadow:0 0 0 1px var(--swring)}
.tn{white-space:nowrap}

/* Edge meter: a 10-yard strip with the end zone at 7+ */
.meter{position:relative;display:inline-block;width:76px;height:8px;border-radius:2px;background:
 linear-gradient(90deg,transparent calc(70% - 1px),var(--goal) calc(70% - 1px) 70%,var(--zone) 70%),repeating-linear-gradient(90deg,var(--hash) 0 1px,transparent 1px 10%),var(--soft);vertical-align:middle;overflow:hidden}
.meter i{position:absolute;left:0;top:1px;bottom:1px;width:var(--v);background:var(--faint);border-radius:1px;opacity:.9}
.meter.m-bet i{background:var(--turf)}.meter.m-flag i{background:var(--flagc)}.meter.m-mid i{background:var(--muted)}
.edge{display:flex;align-items:center;gap:8px;white-space:nowrap;min-height:22px}
.edge b{font:600 16px/1 var(--disp);min-width:26px;text-align:right}
.edge.weak b{color:var(--faint);font-weight:500}
@media (max-width:760px){.meter{width:56px}}

/* Pills (sentence case) */
.pill{display:inline-block;font-size:12px;font-weight:600;padding:1px 7px;border-radius:4px;white-space:nowrap;margin:1px 0;line-height:18px}
.p-good{background:var(--goodbg);color:var(--good)}.p-warn{background:var(--warnbg);color:var(--warn)}
.p-bad{background:var(--badbg);color:var(--bad)}.p-mv{background:transparent;color:var(--muted);box-shadow:inset 0 0 0 1px var(--line)}.p-acc{background:var(--accbg);color:var(--acc)}

/* Controls */
.bar{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:12px}
.chip{font:inherit;font-size:14px;font-weight:500;padding:5px 11px;border-radius:6px;border:1px solid var(--line);background:var(--card);color:var(--muted);cursor:pointer;line-height:20px}
.chip:hover{color:var(--text);border-color:var(--muted)}
.chip.on{background:var(--text);color:var(--bg);border-color:var(--text)}
select.chip{padding-right:6px}
a.chip{text-decoration:none;color:var(--text);display:inline-block}
input[type=search],.mpick input{font:inherit;font-size:15px;padding:6px 10px;border-radius:6px;border:1px solid var(--line);background:var(--card);color:var(--text);min-width:180px;flex:1;max-width:280px}
@media (pointer:coarse){.chip,input[type=search]{min-height:40px}}
.legend{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:13px;color:var(--muted);margin:2px 0 12px;align-items:center}
.legend>span{display:flex;align-items:center;gap:6px}

/* Panels and numbers */
.summary,.help,.mcard,.scard,.chart{background:var(--card);border:1px solid var(--line);border-radius:10px}
.summary{padding:16px 18px;margin-bottom:16px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:0;margin:0 0 18px;border:1px solid var(--line);border-radius:10px;background:var(--card);overflow:hidden}
.card{padding:12px 16px;border-right:1px solid var(--line);min-width:0}
.cards .card:last-child{border-right:0}
.card .l{font-size:13px;color:var(--muted)}
.card .v{font:600 26px/1.15 var(--disp);margin-top:2px}
.card .v .when{display:block;font:400 13px/1.35 var(--ui);color:var(--faint);margin-top:2px}
.card .v .push{font-size:16px;color:var(--muted);font-weight:500}
.big{font:600 20px/1.1 var(--disp);white-space:nowrap}
.big2{font:600 30px/1.1 var(--disp);margin:2px 0 6px}
.big2 .when,.card .v .ci,.card .v .sub,.card .v .when{font-family:var(--ui);font-weight:500;font-size:13px;line-height:1.4}
.card .v .sub{color:var(--muted)}
.score{font-size:13px;margin-top:3px}
.kv{display:flex;justify-content:space-between;gap:12px;font-size:14px;padding:3px 0}
.kv>span:last-child{text-align:right}
.help{padding:10px 16px;margin:0 0 16px;font-size:14px;color:var(--muted)}
.help summary{cursor:pointer;color:var(--text);font-weight:600}
.help p,.help li{margin:8px 0;line-height:1.55;max-width:84ch}.help ul{padding-left:18px;margin:6px 0}
.def{font-size:14px;color:var(--muted);margin:0 0 12px}
.notes{font-size:13px;color:var(--muted);margin-top:8px;line-height:1.45}

/* The week's card */
.summary h3{display:flex;align-items:baseline;gap:10px;flex-wrap:wrap;font:600 21px/1.2 var(--disp);margin:0 0 4px}
.summary h3 .when{font:400 13px var(--ui)}
.summary .grp+.grp{margin-top:16px}
.sitem{display:grid;grid-template-columns:auto 1fr auto;gap:4px 12px;align-items:center;padding:9px 0;border-top:1px solid var(--line);cursor:pointer;font-size:15px}
.sitem:first-of-type{border-top:0}
.sitem .t{font:600 19px/1.2 var(--disp)}.sitem .t.bet{color:var(--text)}
.sitem .g2{color:var(--muted);font-size:14px;margin-left:6px}
.sitem .r{font-size:13px;color:var(--faint);text-align:right;line-height:1.45}
.sitem:hover .t{text-decoration:underline}
.sitem:focus-visible{outline:2px solid var(--acc);outline-offset:-2px}

/* Tables */
.tbl{background:var(--card);border:1px solid var(--line);border-radius:10px;overflow-x:auto}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
th{font-size:13px;font-weight:600;color:var(--muted);text-align:left;padding:10px 12px;border-bottom:1px solid var(--line);white-space:nowrap;vertical-align:bottom}
th .when{display:block;font-weight:400}
td{padding:11px 12px;border-bottom:1px solid var(--line);font-size:15px;vertical-align:top}
tr:last-child td{border-bottom:0}
tr.g{cursor:pointer}tr.g:hover td{background:var(--soft)}tr.g:focus-visible td{outline:2px solid var(--acc);outline-offset:-2px}
tr.g[aria-expanded=true] td{background:var(--soft)}
tr.day td{background:var(--bg);font:600 17px/1.2 var(--disp);color:var(--text);padding:16px 12px 8px;border-bottom:1px solid var(--line)}
tr.day td .when{font:400 13px var(--ui);margin-left:6px}
tr.g.flash td{background:var(--accbg)}
.detail td{background:var(--soft);padding:16px 18px}
.ln{line-height:1.5;min-height:22px;white-space:nowrap}.c-pick .ln{white-space:normal}
.hot{color:var(--acc);font-weight:600}.mid{font-weight:600}b.weak{color:var(--muted);font-weight:500}
.bet{font-weight:600}
.games th:nth-child(1){width:27%}.games th:nth-child(2){width:15%}.games th:nth-child(3),.games th:nth-child(4){width:14%}.games th:nth-child(5){width:12%}
.c-game .tn{display:block;line-height:1.55}
.c-game .tn .at{color:var(--faint);font-size:13px;margin-right:4px}
.wp{display:block;width:96px;height:3px;background:var(--line);border-radius:2px;margin:6px 0 2px;overflow:hidden}
.wp span{display:block;height:100%;background:var(--muted)}
.dgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:22px}
.dgrid h4{margin:0 0 6px;font-size:13px;color:var(--muted);font-weight:600}
.hist{display:flex;align-items:flex-end;gap:2px;height:64px}
.hist div{flex:1;background:var(--series);opacity:.8;border-radius:1px 1px 0 0;min-height:1px}
.hist div.z{opacity:.4}
.spark{margin-top:10px}.vsl{font-size:14px;padding:3px 0;line-height:1.45}.spark svg{width:100%;max-width:300px;height:auto;display:block}
.rbar{display:inline-block;position:relative;width:64px;height:5px;background:var(--soft);border-radius:2px;vertical-align:middle;margin-left:8px}.rbar span{position:absolute;top:0;height:5px;border-radius:2px}.rbar .pos{background:var(--series)}.rbar .neg{background:var(--muted);opacity:.6}
.crng{position:relative;display:inline-block;width:120px;height:8px;background:var(--soft);border-radius:2px;vertical-align:middle}.crng span{position:absolute;top:0;height:8px;background:var(--series);opacity:.45;border-radius:2px}.crng i{position:absolute;top:-3px;width:2px;height:14px;background:var(--text)}
th .sb{font:inherit;color:inherit;background:none;border:0;padding:0;cursor:pointer;text-align:left}th .sb:hover{color:var(--text);text-decoration:underline}th.on{color:var(--text)}th.on .sb:after{content:' ▾';font-size:10px}
.rt th{white-space:normal}.mtbl th,.mtbl td{white-space:normal}
.movers{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin:0 0 12px}.rh{width:100%;max-width:320px;height:auto;display:block}
.btt th{white-space:normal}.btt td{white-space:nowrap}
.mono{font-variant-numeric:tabular-nums}

/* Performance */
.secnav{position:sticky;top:56px;z-index:10;background:var(--bg);display:flex;gap:4px;overflow-x:auto;white-space:nowrap;padding:8px 0;margin:-8px 0 14px;border-bottom:1px solid var(--line)}
.secnav a{color:var(--muted);text-decoration:none;font-size:14px;font-weight:500;padding:4px 10px;border-radius:6px}.secnav a:hover{background:var(--soft);color:var(--text)}
h2[id],.summary[id]{scroll-margin-top:110px}
.glance{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:20px}
.gblock .l{font-size:14px;font-weight:600;color:var(--muted)}
.gtxt{font-size:14px;color:var(--muted);line-height:1.5}
.score2{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:14px}.scard{padding:16px 18px}.scard h3{font:600 20px var(--disp);margin:0}
.chartgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:14px}.chart{padding:14px 16px}.chart h4{margin:0 0 8px}.chart svg{width:100%;height:auto;display:block}
.chart .tbl{border:0;border-radius:0;background:none}
.ci{display:block;font-size:13px;font-weight:500}.ci.warnc{color:var(--warn)}.ci.up{color:var(--good)}.ci.down{color:var(--bad)}
.okbox{font-size:14px;color:var(--muted);margin:12px 0 0}.okbox.bad{color:var(--warn)}
.mh{margin:22px 0 8px;font-size:16px}
.mon{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:14px}

/* Matchup */
.mpick{display:flex;flex-wrap:wrap;gap:10px;align-items:flex-end;margin-bottom:8px}.mpick label{display:flex;flex-direction:column;font-size:13px;font-weight:600;color:var(--muted);gap:5px}
.mpick input{min-width:230px}
.venue{display:flex;gap:0}.venue .chip{border-radius:0;margin-left:-1px}.venue .chip:first-child{border-radius:6px 0 0 6px;margin-left:0}.venue .chip:last-child{border-radius:0 6px 6px 0}
.mcard{padding:20px;margin-top:16px}
.mhead{display:grid;grid-template-columns:1fr auto 1fr;align-items:end;gap:10px}.mteam{font-size:16px;font-weight:600}.mscore{font:600 64px/1 var(--disp);margin-top:4px}
.mvs{text-align:center;color:var(--muted);font-size:13px}.mat{font:600 22px var(--disp);color:var(--faint)}
.mcards{margin:18px 0 0}.mnote{font-size:14px;color:var(--muted);margin-top:14px;line-height:1.6}.mtry{margin-top:12px}
.mtbl td:first-child{color:var(--muted)}.vtbl tr.on td{background:var(--soft)}.vtbl tr.on td:first-child{color:var(--text);font-weight:600}
.presets{display:flex;flex-wrap:wrap;gap:6px}.scen{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin:12px 0 0;font-size:14px;color:var(--muted)}.scen input[type=range]{accent-color:var(--turf);width:180px}
.eq{display:flex;flex-wrap:wrap;align-items:center;gap:8px 14px;margin:4px 0 8px}.eq>span{display:flex;flex-direction:column}.eq b{font:600 20px var(--disp)}.eq .op{font-size:20px;color:var(--faint)}.eq .when{display:block}
.wbar{display:flex;gap:2px;height:6px;margin:8px 0 4px}.wbar span{display:block;height:100%;border-radius:2px;background:var(--line)}.wbar span.fav{background:var(--series)}
#swap{align-self:flex-end;font-size:16px;padding:6px 12px}
@media (max-width:760px){.mpick input{min-width:0;width:100%;max-width:none}.mpick label{flex:1 1 100%}.mscore{font-size:48px}.mcards{grid-template-columns:1fr 1fr}.mcards .card:nth-child(3){grid-column:1/-1}}

/* Method page */
.doc{max-width:760px}
.doc h2{margin-top:40px}.doc p,.doc li{font-size:16px;line-height:1.65;color:var(--text)}.doc li{margin:6px 0}
.doc .sub{font-size:15px}
.doc dl{margin:0}.doc dt{font-weight:600;margin-top:12px}.doc dd{margin:2px 0 0;color:var(--muted)}
.docwrap{display:grid;grid-template-columns:minmax(0,760px) 190px;gap:56px;align-items:start}
.docwrap .doc{grid-column:1;grid-row:1}
.toc{grid-column:2;grid-row:1;position:sticky;top:80px;display:flex;flex-direction:column;gap:2px;border-left:1px solid var(--line);padding-left:14px}
.toc a{color:var(--muted);text-decoration:none;font-size:14px;padding:3px 0}.toc a:hover{color:var(--text)}
.doc h2[id]{scroll-margin-top:72px}
@media (max-width:960px){.docwrap{display:block}.toc{position:static;flex-direction:row;flex-wrap:wrap;gap:4px 14px;border:0;padding:0;margin:0 0 8px}}

/* Phones: the games table becomes stacked rows */
@media (max-width:760px){
 td,th{padding:9px 8px;font-size:14px}
 table.games thead{display:none}
 table.games tr.g{display:grid;grid-template-columns:1fr auto;border-bottom:1px solid var(--line)}
 table.games tr.g td{border:0;padding:12px 14px 2px}
 table.games td.c-proj{text-align:right}
 table.games td.c-pick{grid-column:1/-1;padding:4px 14px 14px}
 table.games tr.detail td{display:block}table.games tr.day td{display:block}
 .cards{grid-template-columns:repeat(2,1fr)}.card{border-bottom:1px solid var(--line)}.cards .card:nth-child(2n){border-right:0}
 .card .v{font-size:23px}
 .sitem{grid-template-columns:auto 1fr}.sitem .r{grid-column:1/-1;text-align:left}
 .wp{margin-left:auto}.rbar{display:none}}
@media print{:root{--bg:#fff;--card:#fff;--soft:#f2f4f6;--text:#111;--muted:#444;--faint:#555;--line:#ccc}
 .top,.secnav,.bar,#swap,.venue,.skip,.banner,#filters,.legend,a.lnk,.theme{display:none!important}.tbl{overflow:visible}details.help{display:none}body{font-size:12px}}
"""
NEW_CSS = r"""
/* ===== 2026 redesign: shell ===== */
body{background:var(--bg)}
.wrap{max-width:1240px;padding:22px 24px 80px}
h1{font:600 40px/1.06 var(--serif);letter-spacing:-.012em;margin:0}
h2{font:600 26px/1.2 var(--serif);letter-spacing:-.005em}
.mh{font:600 21px/1.25 var(--serif);margin:28px 0 10px}
@media (max-width:760px){h1{font-size:32px}.wrap{padding:16px 16px 96px}}
.ovl{font:700 12px/1.2 var(--ui);letter-spacing:.09em;text-transform:uppercase;color:var(--acc)}
.cap{font:600 11.5px/1.3 var(--ui);letter-spacing:.08em;text-transform:uppercase;color:var(--faint)}
.num{font-family:var(--disp);font-variant-numeric:tabular-nums}
.phead{display:flex;flex-wrap:wrap;align-items:flex-end;justify-content:space-between;gap:10px 24px;margin:6px 0 18px}
.phead .pt{min-width:0}
.phead .sub{margin-top:6px}

.top{position:sticky;top:0;z-index:40;background:var(--nav);color:var(--navtext);border:0;box-shadow:0 1px 0 rgba(0,0,0,.25)}
.top .in{max-width:1240px;margin:0 auto;padding:0 24px;height:58px;display:flex;align-items:center;gap:22px}
.brand{display:flex;align-items:center;gap:10px;text-decoration:none;color:var(--navtext);font:700 19px/1 var(--disp);letter-spacing:.08em;text-transform:uppercase;white-space:nowrap}
.brand .mk{width:26px;height:26px;flex:none;display:block}
.brand small{font:600 11px var(--ui);letter-spacing:.1em;color:var(--navmuted);margin-left:2px}
.top nav{display:flex;gap:2px;align-items:stretch;height:100%;margin-left:6px}
.top nav a{display:flex;align-items:center;padding:0 13px;text-decoration:none;color:var(--navmuted);font:600 15px var(--ui);border-bottom:3px solid transparent;margin-bottom:0;border-top:3px solid transparent}
.top nav a:hover{color:#fff}
.top nav a.on{color:#fff;border-bottom-color:var(--acc)}
:root[data-theme=dark] .top nav a.on,:root:not([data-theme=light]) .top nav a.on{border-bottom-color:var(--acc)}
.gs{position:relative;margin-left:auto;flex:0 1 280px}
.gs input{width:100%;font:500 14px var(--ui);color:#fff;background:rgba(255,255,255,.07);border:1px solid var(--navline);border-radius:8px;padding:8px 34px 8px 34px;min-width:0;max-width:none}
.gs input::placeholder{color:var(--navmuted)}
.gs input:focus{outline:2px solid var(--acc);outline-offset:1px;background:rgba(255,255,255,.12)}
.gs .ic{position:absolute;left:11px;top:50%;width:15px;height:15px;transform:translateY(-50%);color:var(--navmuted);pointer-events:none}
.gs kbd{position:absolute;right:9px;top:50%;transform:translateY(-50%);font:600 11px var(--ui);color:var(--navmuted);border:1px solid var(--navline);border-radius:4px;padding:0 5px;line-height:17px}
.qres{position:absolute;top:calc(100% + 6px);left:0;right:0;min-width:300px;background:var(--card);color:var(--text);border:1px solid var(--line);border-radius:10px;box-shadow:0 10px 30px rgba(0,0,0,.22);padding:6px;z-index:60;max-height:70vh;overflow:auto}
.qres[hidden]{display:none}
.qres a{display:flex;align-items:center;gap:10px;padding:8px 10px;border-radius:7px;text-decoration:none;font-size:14px}
.qres a .when{margin-left:auto;white-space:nowrap}
.qres a:hover,.qres a.on{background:var(--soft)}
.qres .cap{padding:8px 10px 4px}
.top .theme{background:transparent;border:1px solid var(--navline);color:var(--navmuted);height:34px}
.top .theme:hover{color:#fff;border-color:var(--navmuted)}
.navs{display:none}

/* status strip */
.status{background:var(--card);border-bottom:1px solid var(--line)}
.status .in{max-width:1240px;margin:0 auto;padding:7px 24px;display:flex;align-items:center;gap:10px 14px;flex-wrap:wrap;font-size:13.5px}
.status .susp{display:inline-flex;align-items:center;gap:7px;font-weight:700;color:var(--bad)}
.status .susp:before{content:"";width:8px;height:8px;border-radius:50%;background:var(--bad);box-shadow:0 0 0 3px var(--badbg)}
.status .msg{color:var(--muted)}
.status a{color:var(--acc);font-weight:600;text-decoration:none}.status a:hover{text-decoration:underline}
.status .stamp{margin-left:auto;font:600 11.5px var(--ui);letter-spacing:.08em;text-transform:uppercase;color:var(--faint);white-space:nowrap}
.status .stamp b{color:var(--muted);font-weight:700}
@media (max-width:760px){.status .in{padding:7px 16px}.status .msg{display:none}.status .stamp{display:none}.status .why{margin-left:auto}}

/* sub-navigation inside a section */
.subnav{display:flex;gap:4px;margin:-4px 0 18px;border-bottom:1px solid var(--line);overflow-x:auto}
.subnav a{padding:8px 12px;font:600 14px var(--ui);color:var(--muted);text-decoration:none;border-bottom:2px solid transparent;margin-bottom:-1px;white-space:nowrap}
.subnav a:hover{color:var(--text)}
.subnav a.on{color:var(--text);border-bottom-color:var(--acc)}

/* phones: bottom tab bar */
.tabbar{display:none}
@media (max-width:760px){
 .top .in{height:52px;padding:0 14px;gap:10px}
 .top nav{display:none}
 .brand{font-size:17px}.brand .mk{width:23px;height:23px}
 .gs{flex:1 1 auto}.gs kbd{display:none}.gs input{padding:7px 10px 7px 32px}
 .qres{position:fixed;left:10px;right:10px;top:58px;min-width:0}
 .top .theme{display:none}
 .tabbar{display:grid;grid-template-columns:repeat(5,1fr);position:fixed;left:0;right:0;bottom:0;z-index:45;background:var(--card);border-top:1px solid var(--line);padding:4px 4px calc(4px + env(safe-area-inset-bottom))}
 .tabbar a,.tabbar button{display:flex;flex-direction:column;align-items:center;gap:2px;padding:6px 2px;font:600 11px var(--ui);color:var(--faint);text-decoration:none;background:none;border:0;cursor:pointer}
 .tabbar svg{width:22px;height:22px}
 .tabbar .on{color:var(--acc)}
 .note{margin-bottom:24px}}
.sheet{position:fixed;inset:auto 0 0 0;z-index:70;background:var(--card);border-top:1px solid var(--line);border-radius:16px 16px 0 0;padding:14px 16px calc(18px + env(safe-area-inset-bottom));box-shadow:0 -12px 40px rgba(0,0,0,.25)}
.sheet[hidden]{display:none}
.sheet a,.sheet button.row{display:flex;justify-content:space-between;align-items:center;width:100%;padding:12px 4px;border:0;border-bottom:1px solid var(--line);background:none;font:600 16px var(--ui);color:var(--text);text-decoration:none;text-align:left}
.scrim{position:fixed;inset:0;background:rgba(5,12,22,.45);z-index:65}.scrim[hidden]{display:none}

/* ===== shared pieces ===== */
.bdg{display:inline-grid;place-items:center;min-width:38px;height:24px;padding:0 5px;border-radius:5px;background:var(--c,#5b6676);color:var(--fg,#fff);font:700 12px/1 var(--disp);letter-spacing:.05em;flex:none;box-shadow:inset 0 0 0 1px var(--bdgring,rgba(0,0,0,.08))}
.bdg.lg{min-width:54px;height:34px;font-size:16px;border-radius:7px}
.star{background:none;border:0;cursor:pointer;color:var(--faint);padding:4px;border-radius:6px;line-height:0}
.star svg{width:19px;height:19px}
.star:hover{color:var(--text);background:var(--soft)}
.star[aria-pressed=true]{color:#D99A13}
.star[aria-pressed=true] svg path{fill:currentColor}
.btn{display:inline-flex;align-items:center;gap:6px;font:600 14px var(--ui);padding:7px 13px;border-radius:8px;border:1px solid var(--line2);background:var(--card);color:var(--text);text-decoration:none;cursor:pointer;line-height:20px}
.btn:hover{border-color:var(--muted)}
.btn.pri{background:var(--acc);border-color:var(--acc);color:#fff}.btn.pri:hover{background:var(--acc2);border-color:var(--acc2)}
:root[data-theme=dark] .btn.pri{color:#1a0e05}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]) .btn.pri{color:#1a0e05}}
.chip{border-radius:999px;padding:5px 13px;background:var(--card)}
.chip.on{background:var(--nav);color:#fff;border-color:var(--nav)}
:root[data-theme=dark] .chip.on{background:var(--text);color:var(--bg);border-color:var(--text)}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]) .chip.on{background:var(--text);color:var(--bg);border-color:var(--text)}}
.chip .n{font:600 12px var(--ui);color:inherit;opacity:.7;margin-left:4px}
.panel{background:var(--card);border:1px solid var(--line);border-radius:12px;box-shadow:var(--shadow)}
.tbl,.summary,.help,.chart,.scard,.mcard,.cards{box-shadow:var(--shadow);border-radius:12px}
.seg{display:inline-flex;border:1px solid var(--line2);border-radius:8px;overflow:hidden;background:var(--card)}
.seg button,.seg a{font:600 13.5px var(--ui);padding:6px 12px;border:0;background:none;color:var(--muted);cursor:pointer;text-decoration:none;border-left:1px solid var(--line)}
.seg>:first-child{border-left:0}
.seg .on{background:var(--soft);color:var(--text)}
.wbar2{display:flex;height:8px;border-radius:4px;overflow:hidden;background:var(--soft)}
.wbar2 span{display:block;height:100%}
.up{color:var(--good)}.down{color:var(--bad)}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%;background:var(--acc);margin-right:6px;vertical-align:1px}

/* ===== Games board ===== */
.ins{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px;margin:0 0 18px}
.ins .panel{padding:13px 15px 10px}
.ins h3{font:700 12px var(--ui);letter-spacing:.08em;text-transform:uppercase;color:var(--faint);margin:0 0 6px;display:flex;justify-content:space-between;gap:8px}
.ins h3 a{color:var(--acc);text-decoration:none;letter-spacing:.04em}
.ins .it{display:flex;align-items:center;gap:8px;padding:6px 0;border-top:1px solid var(--line);font-size:14px;cursor:pointer;text-decoration:none}
.ins .it:first-of-type{border-top:0}
.ins .it .r{margin-left:auto;font:600 15px var(--disp);white-space:nowrap}
.ins .it:hover .t{text-decoration:underline}
.ins .t{min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.fbar{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin:0 0 14px}
.fbar .sp{flex:1}
.fbar select.chip{border-radius:8px}
.board{display:grid;grid-template-columns:minmax(0,1fr) 360px;gap:22px;align-items:start}
@media (max-width:1060px){.board{grid-template-columns:1fr}.board .side{display:none}}
.glist{background:var(--card);border:1px solid var(--line);border-radius:12px;box-shadow:var(--shadow);overflow:hidden}
.dayh{display:grid;grid-template-columns:86px minmax(0,1fr) 62px 62px 176px 40px;align-items:end;gap:0 10px;padding:14px 16px 8px;background:var(--soft);border-bottom:1px solid var(--line);font:700 11.5px var(--ui);letter-spacing:.08em;text-transform:uppercase;color:var(--faint)}
.dayh .d{color:var(--text)}
.dayh .rt{text-align:right}
.gm{display:grid;grid-template-columns:86px minmax(0,1fr) 62px 62px 176px 40px;gap:0 10px;align-items:center;padding:11px 16px;border-bottom:1px solid var(--line);cursor:pointer;position:relative}
.gm:last-child{border-bottom:0}
.gm:hover{background:var(--soft)}
.gm.sel{background:var(--accbg)}
.gm.sel:before{content:"";position:absolute;left:0;top:0;bottom:0;width:3px;background:var(--acc)}
.gm:focus-visible{outline:2px solid var(--acc);outline-offset:-2px}
.gm .tm2{display:contents}
.gm .time{font:600 14px var(--ui);color:var(--muted);align-self:start;padding-top:3px;line-height:1.35}
.gm .time .when{display:block;font-size:12px}
.gm .teams{display:flex;flex-direction:column;gap:7px;min-width:0}
.gm .tl{display:flex;align-items:center;gap:10px;min-width:0;font-size:15.5px}
.gm .tl .nm{min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.gm .tl.fav .nm{font-weight:700}
.gm .tl .nm a{text-decoration:none}.gm .tl .nm a:hover{text-decoration:underline}
.gm .tl .rk{font:600 12px var(--ui);color:var(--faint)}
.gm .col{display:flex;flex-direction:column;gap:7px;text-align:right}
.gm .col span{height:24px;display:flex;align-items:center;justify-content:flex-end}
.gm .pts{font:600 20px var(--disp)}
.gm .tl.fav~* .pts{}
.gm .wpc{font:600 15px var(--disp);color:var(--muted)}
.gm .wpc.fav{color:var(--text)}
.gm .ms{text-align:right;font:600 15px var(--ui);white-space:nowrap;display:flex;align-items:center;justify-content:flex-end;gap:8px}
.gm .ms>span:first-child{white-space:normal;min-width:0;text-wrap:balance}
.gm .ms .sub2{display:block;font:500 12px var(--ui);color:var(--faint);margin-top:2px}
.gm .ms .chev{color:var(--faint)}
.gm .fin{font:700 11px var(--ui);letter-spacing:.06em;text-transform:uppercase;color:var(--faint)}
.gm .fin.ok{color:var(--good)}.gm .fin.no{color:var(--bad)}
.gm .tags{display:flex;gap:5px;flex-wrap:wrap;margin-top:2px}
.gm .stx{grid-column:2/-1;display:flex;gap:6px;flex-wrap:wrap;margin-top:8px}
.xr{grid-column:2/-2;display:flex;flex-wrap:wrap;gap:4px 18px;margin-top:8px;font-size:13px;color:var(--muted)}
.xr.adv,.xr.mkt{display:none}
.mode-advanced .xr.adv,.mode-market .xr.mkt{display:flex}
.xr b{color:var(--text);font-weight:600}
.gdet{grid-column:1/-1;margin-top:10px;cursor:auto}
@media (max-width:760px){
 .dayh{grid-template-columns:minmax(0,1fr) 52px 52px;padding:12px 14px 7px}
 .dayh .h-time,.dayh .h-ms,.dayh .h-st,.dayh .h-mu{display:none}
 .ins{display:flex;overflow-x:auto;scroll-snap-type:x mandatory;gap:10px;padding-bottom:6px;scrollbar-width:thin}
 .ins .panel{flex:0 0 86%;scroll-snap-align:start}
 .gm{grid-template-columns:minmax(0,1fr) 52px 52px;padding:12px 14px}
 .gm .time{grid-column:1/-1;grid-row:1;padding:0 0 6px;font-size:12.5px}
 .gm .time .when{display:inline;margin-left:6px}
 .gm .ms{grid-column:1/-1;justify-content:flex-start;margin-top:8px;font-size:14px}
 .gm .ms .sub2{display:inline;margin:0 0 0 6px}
 .gm .stb{position:absolute;right:8px;top:6px}
 .xr{grid-column:1/-1}.gm .stx{grid-column:1/-1}}
.empty{padding:28px 18px;text-align:center;color:var(--muted)}

/* side panel: who moved */
.side{position:sticky;top:76px}
.side .panel{padding:16px 18px}
.side h3{font:600 22px/1.2 var(--serif);margin:4px 0 2px}
.side .sc{display:flex;align-items:baseline;gap:10px;margin:10px 0 4px}
.wm{width:100%;border-collapse:collapse;margin:8px 0 6px}
.wm th{font:700 11px var(--ui);letter-spacing:.08em;text-transform:uppercase;color:var(--faint);padding:6px 0;border-bottom:1px solid var(--line);text-align:right}
.wm th:first-child,.wm td:first-child{text-align:left}
.wm td{padding:8px 0;border-bottom:1px solid var(--line);font:600 17px var(--disp);text-align:right}
.wm td:first-child{font:600 14px var(--ui)}
.wm tr:last-child td{border-bottom:0}
.gap{display:flex;align-items:baseline;gap:8px;margin:10px 0 2px}
.gap b{font:700 34px/1 var(--disp)}
.side p{font-size:14px;color:var(--muted);margin:6px 0}
.mvchart svg{width:100%;height:auto;display:block}
.fz{margin-top:10px}
.fz .kv{font-size:13.5px}
.lk{display:inline-flex;align-items:center;gap:4px;color:var(--acc);font:600 14px var(--ui);text-decoration:none}
.lk:hover{text-decoration:underline}
.lks{display:flex;flex-wrap:wrap;gap:6px 16px;margin-top:12px}

/* ===== Team page ===== */
.thero{position:relative;background:var(--card);border:1px solid var(--line);border-radius:14px;padding:22px 24px 20px;box-shadow:var(--shadow);overflow:hidden}
.thero:before{content:"";position:absolute;left:0;right:0;top:0;height:6px;background:linear-gradient(90deg,var(--c,#5b6676) 0 70%,var(--c2,var(--c,#5b6676)) 70%)}
.thero .row1{display:flex;flex-wrap:wrap;align-items:center;gap:14px 18px}
.thero h1{font-size:44px}
.thero .acts{margin-left:auto;display:flex;gap:8px;flex-wrap:wrap}
.tiles{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:0;margin-top:20px;border-top:1px solid var(--line)}
.tiles>div{padding:14px 16px 2px 0}
.tiles>div+div{padding-left:16px;border-left:1px solid var(--line)}
.tiles .v{font:700 30px/1.1 var(--disp);margin-top:4px;white-space:nowrap}
.tiles .v small{font:600 14px var(--ui);color:var(--faint);margin-left:4px}
@media (max-width:760px){.tiles{grid-template-columns:repeat(2,1fr)}.tiles>div{padding:12px 10px 4px 0!important;border-left:0!important;border-top:1px solid var(--line)}.thero{padding:18px 16px}.thero h1{font-size:34px}.thero .acts{margin-left:0}}
.tgrid{display:grid;grid-template-columns:minmax(0,1.6fr) minmax(0,1fr);gap:18px;margin-top:18px;align-items:start}
@media (max-width:960px){.tgrid{grid-template-columns:minmax(0,1fr)}}
.tgrid .panel{padding:16px 18px}
.tgrid h2{font-size:21px;margin:0 0 2px}
.rchart svg{width:100%;height:auto;display:block;margin-top:8px}
.ng .vsr{display:grid;grid-template-columns:1fr auto auto;gap:4px 14px;align-items:center;margin:10px 0 4px}
.ng .vsr b{font:600 18px var(--disp)}
.sched{width:100%;border-collapse:collapse}
.sched td{padding:9px 6px;border-bottom:1px solid var(--line);font-size:14.5px;vertical-align:middle}
.sched tr:last-child td{border-bottom:0}
.sched td:first-child,.sched td:last-child{width:1%;white-space:nowrap}
.sched .res{font:700 12px var(--ui);letter-spacing:.05em}
.sched .W{color:var(--good)}.sched .L{color:var(--bad)}
.sched a{text-decoration:none}.sched a:hover{text-decoration:underline}
.prob{display:inline-block;width:64px;height:6px;background:var(--soft);border-radius:3px;overflow:hidden;vertical-align:middle;margin-left:8px}
.prob span{display:block;height:100%;background:var(--acc)}
.cats{display:grid;grid-template-columns:1fr 1fr;gap:6px 18px}
@media (max-width:560px){.cats{grid-template-columns:1fr}}

/* ===== Matchup ===== */
.mtop{display:flex;flex-wrap:wrap;align-items:center;gap:10px;margin:0 0 16px}
.mtop .pick{display:flex;align-items:center;gap:8px;background:var(--card);border:1px solid var(--line2);border-radius:10px;padding:4px 6px 4px 10px}
.mtop .pick input{border:0;background:none;padding:6px 4px;font:600 16px var(--ui);min-width:150px;max-width:220px;color:var(--text)}
.mtop .pick input:focus{outline:none}
.mtop .pick:focus-within{outline:2px solid var(--acc);outline-offset:1px}
.mtop .vs{font:600 15px var(--serif);color:var(--faint)}
.mtop .sp{flex:1}
.mhero{background:var(--card);border:1px solid var(--line);border-radius:14px;box-shadow:var(--shadow);overflow:hidden}
.mhero .bands{display:grid;grid-template-columns:1fr 1fr;height:6px}
.mhero .bands span{background:var(--c,#5b6676)}
.mhero .in{padding:20px 24px 22px}
.mrow{display:grid;grid-template-columns:1fr auto 1fr;align-items:center;gap:14px}
.mrow .tm{display:flex;align-items:center;gap:12px;min-width:0}
.mrow .tm.r{justify-content:flex-end;text-align:right}
.mrow .tm .nm{font:600 30px/1.1 var(--serif);min-width:0}
.mrow .tm .nm a{text-decoration:none}.mrow .tm .nm a:hover{text-decoration:underline}
.mrow .meta{font:600 11.5px var(--ui);letter-spacing:.08em;text-transform:uppercase;color:var(--faint);margin-top:3px}
.mscore2{text-align:center}
.mscore2 .v{font:700 76px/1 var(--disp);letter-spacing:.01em;white-space:nowrap}
.mscore2 .v i{font-style:normal;color:var(--faint);font-weight:500;margin:0 8px}
.mscore2 .s{font:600 15px var(--ui);color:var(--muted);margin-top:6px}
.mscore2 .cap{margin-bottom:4px}
.wpb{margin-top:18px}
.wpb .lab{display:flex;justify-content:space-between;align-items:baseline;margin-bottom:6px;font:600 14px var(--ui)}
.wpb .lab b{font:700 22px var(--disp);margin-right:6px}
.wpb .lab .cap{align-self:center}
.wpb .wbar2{height:12px;border-radius:6px}
@media (max-width:760px){.mrow{grid-template-columns:1fr 1fr}.mscore2{grid-column:1/-1;grid-row:2}.mrow .tm .nm{font-size:21px}.mscore2 .v{font-size:58px}.mhero .in{padding:16px}}
.mgrid{display:grid;grid-template-columns:minmax(0,1.25fr) minmax(0,1fr);gap:18px;margin-top:18px;align-items:start}
@media (max-width:960px){.mgrid{grid-template-columns:1fr}}
.mgrid .panel{padding:16px 18px}
.mgrid h2{font-size:21px;margin:0 0 8px}
.st{width:100%;border-collapse:collapse}
.st th{font:700 11px var(--ui);letter-spacing:.08em;text-transform:uppercase;color:var(--faint);text-align:right;padding:6px 4px;border-bottom:1px solid var(--line)}
.st th:first-child{text-align:left}
.st td{padding:9px 4px;border-bottom:1px solid var(--line);text-align:right;font:600 17px var(--disp);white-space:nowrap}
.st td:first-child{text-align:left;font:500 14.5px var(--ui);color:var(--muted)}
.st td small{font:600 12px var(--ui);color:var(--faint);margin-left:4px}
.st tr:last-child td{border-bottom:0}
.st td.best{color:var(--text)}
.h2h{display:grid;grid-template-columns:1fr 150px 1fr;align-items:center;gap:6px 10px;margin:6px 0}
.h2h .b{height:10px;background:var(--soft);border-radius:5px;position:relative;overflow:hidden}
.h2h .b span{position:absolute;top:0;bottom:0;border-radius:5px;background:var(--c,#5b6676)}
.h2h .b.l span{right:0}.h2h .b.r span{left:0}
.h2h .lab{text-align:center;font:600 12.5px var(--ui);color:var(--muted);line-height:1.25}
.h2h .vals{display:flex;justify-content:space-between;font:600 14px var(--disp);grid-column:1/-1;margin-top:-4px;color:var(--faint)}
.h2h .vals b{color:var(--text)}
.venues .vr{display:grid;grid-template-columns:1fr auto auto;gap:6px 16px;align-items:center;padding:9px 0;border-bottom:1px solid var(--line)}
.venues .vr:last-of-type{border-bottom:0}
.venues .vr.on{font-weight:700}
.venues .vr b{font:700 19px var(--disp)}
.venues .vr .bar{height:6px;background:var(--soft);border-radius:3px;grid-column:1/-1;margin:2px 0 0;overflow:hidden}
.venues .vr .bar span{display:block;height:100%;background:var(--acc)}
.stand{font-size:15px;line-height:1.55}
.stand b{font-weight:700}
.assume{margin-top:12px}
.assume[hidden]{display:none}

/* ===== Playoff ===== */
.brk{display:grid;grid-template-columns:repeat(4,minmax(200px,1fr));gap:8px 18px;align-items:stretch;overflow-x:auto;padding-bottom:6px}
.brk .rd{display:flex;flex-direction:column;justify-content:space-around;gap:14px;min-height:100%}
.brk .rh{font:700 11.5px var(--ui);letter-spacing:.08em;text-transform:uppercase;color:var(--faint);margin-bottom:2px}
.bm{background:var(--card);border:1px solid var(--line);border-radius:10px;box-shadow:var(--shadow);overflow:hidden}
.bm .bt{display:grid;grid-template-columns:22px 40px minmax(0,1fr) auto;gap:8px;align-items:center;padding:8px 10px;font-size:14px;border-top:1px solid var(--line)}
.bm .bt:first-of-type{border-top:0}
.bm .bt .sd{font:700 12px var(--ui);color:var(--faint);text-align:right}
.bm .bt .nm{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.bm .bt .p{font:700 16px var(--disp)}
.bm .bt.out{opacity:.5}
.bm .bt.win .nm{font-weight:700}
.bm .foot{font-size:12px;color:var(--faint);padding:5px 10px;background:var(--soft);border-top:1px solid var(--line)}
@media (max-width:760px){.brk{grid-template-columns:repeat(4,200px)}}
.odds td .prob{width:90px}

/* old pages in the new frame */
.phead h1#ptitle:empty{display:none}
.phead[hidden]{display:none}
.top .theme{font-size:13px}
tr.day td{font:700 12px var(--ui);letter-spacing:.08em;text-transform:uppercase;color:var(--faint);background:var(--soft)}
.card .v,.big2,.mscore,.sitem .t{font-family:var(--disp)}
.summary h3,.scard h3{font-family:var(--serif)}
.secnav{top:58px}
@media (max-width:760px){.secnav{top:52px}}
@media print{.top,.status,.tabbar,.sheet,.scrim,.side{display:none!important}}
/* flag and bet rows on Lines & flags: reasons sit under the pick instead of squeezing it */
.sitem{grid-template-columns:auto minmax(0,1fr);align-items:start}
.sitem .r{grid-column:2;text-align:left}
.sitem .pill{margin-top:2px}
/* interactive bracket */
.pbar{display:flex;flex-wrap:wrap;align-items:center;gap:10px 14px;margin:0 0 14px;font-size:14px;color:var(--muted)}
.pbar span{margin-right:auto}
.bm button.bt{width:100%;background:none;border:0;border-top:1px solid var(--line);color:inherit;font:inherit;text-align:left;cursor:pointer}
.bm button.bt:first-of-type{border-top:0}
.bm button.bt:hover{background:var(--soft)}
.bm button.bt:focus-visible{outline:2px solid var(--acc);outline-offset:-2px}
.bm .bt.mine{background:var(--accbg);box-shadow:inset 3px 0 0 var(--acc)}
.bm .bt.mine .nm{font-weight:700}
.champ{display:flex;align-items:center;gap:16px;background:var(--card);border:1px solid var(--line);border-left:6px solid var(--c,var(--acc));border-radius:12px;padding:14px 18px;margin:0 0 16px;box-shadow:var(--shadow)}
.champ .cn{font:600 26px/1.1 var(--serif);margin:2px 0 4px}
.finals{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px}
.finals .fg{padding:13px 15px}
.finals .tm{display:flex;flex-wrap:wrap;align-items:center;gap:6px;font-weight:600}
.finals .fp{margin:8px 0 4px;font-size:15px}
.finals .fp b{font:700 20px var(--disp)}
.mh .when{font:500 13px var(--ui);letter-spacing:0}
.odds .dl{font:600 12px var(--ui);margin-left:6px}
/* weekly report card */
.cardl{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:10px}
.ci2{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:11px 14px}
.ci2 .hd{display:flex;flex-wrap:wrap;align-items:baseline;gap:4px 10px}
.ci2 .mi{margin-left:auto;font-size:13.5px;color:var(--muted)}
.ci2 ul{margin:6px 0 0;padding-left:18px;font-size:13.5px;color:var(--muted)}
.ci2 li{margin:2px 0}
.wc{margin:8px 0 0;font-size:14px;padding-top:8px;border-top:1px solid var(--line)}
.wc .when{display:block;margin-top:3px}
.insd{margin-top:6px}.insd summary{cursor:pointer;font-size:13.5px;font-weight:600;color:var(--acc)}
.insd[open] summary{margin-bottom:4px}
"""
CSS = TOKENS + LEGACY_CSS + NEW_CSS

LOGO = ('<svg class="mk" viewBox="0 0 26 26" aria-hidden="true"><rect width="26" height="26" rx="6" fill="#AE490D"/>'
        '<path d="M6.2 19.8c-.9-5.6 2.6-11.6 8.9-13.3 1.8-.5 3.6-.5 4.9-.3.9 5.6-2.6 11.6-8.9 13.3-1.8.5-3.6.5-4.9.3z" fill="#fff"/>'
        '<path d="M9.6 16.4l6.8-6.8M11.3 12.4l1.3 1.3M12.9 10.8l1.3 1.3M14.5 9.2l1.3 1.3" stroke="#AE490D" stroke-width="1.3" stroke-linecap="round"/></svg>')
SEARCH_ICON = ('<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><circle cx="7" cy="7" r="4.8" fill="none" stroke="currentColor" stroke-width="1.7"/>'
               '<path d="M10.6 10.6L14 14" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/></svg>')
TAB_ICONS = {
    "games": '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3.5" y="5" width="17" height="15" rx="2.5" fill="none" stroke="currentColor" stroke-width="1.7"/><path d="M3.5 9.5h17M8 3v4M16 3v4M7.5 13.5h4M7.5 16.5h7" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/></svg>',
    "matchup": '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 8h13l-3.5-3.5M20 16H7l3.5 3.5" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    "teams": '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3l7.5 3v5.5c0 4.6-3.2 8.2-7.5 9.5-4.3-1.3-7.5-4.9-7.5-9.5V6z" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round"/></svg>',
    "saved": '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3.6l2.6 5.3 5.9.86-4.27 4.15 1 5.87L12 17.02l-5.23 2.76 1-5.87L3.5 9.76l5.9-.86z" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round"/></svg>',
    "more": '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="5.5" cy="12" r="1.8" fill="currentColor"/><circle cx="12" cy="12" r="1.8" fill="currentColor"/><circle cx="18.5" cy="12" r="1.8" fill="currentColor"/></svg>',
}

# Page key -> top-level section, and each section's own tabs
SECTION = {"games": "games", "lines": "games", "playoff": "games", "p": "games", "m": "matchup", "t": "teams",
           "team": "teams", "r": "results", "x": "research", "v2": "research"}
TOP = (("games", "index.html", "Games"), ("matchup", "matchup.html", "Matchup"), ("teams", "ratings.html", "Teams"),
       ("results", "report.html", "Results"), ("research", "method.html", "Research"))
SUBNAV = {"games": (("games", "index.html", "Board"), ("lines", "lines.html", "Lines &amp; flags"), ("playoff", "playoff.html", "Playoff")),
          "research": (("x", "method.html", "How it works"), ("v2", "v2.html", "Model 2.0"))}


def NAV(on, title="", head=True):
    """The frame above every page's content. `on` is the page's key (see SECTION)."""
    sec = SECTION.get(on, on)
    links = "".join(f'<a href="{h}"{" class=on aria-current=page" if k == sec else ""}>{l}</a>' for k, h, l in TOP)
    susp = getattr(C, "BETS_SUSPENDED", False)
    status = ('<div class="status" role="note"><div class="in">'
              + ('<span class="susp">Bets suspended</span><span class="msg">All picks are tracked on paper only.</span>'
                 '<a class="why" href="method.html#suspended">Read why ›</a>' if susp else
                 '<span class="msg">Projections update several times a day. Sportsbook lines are never model inputs.</span>')
              + '<span class="stamp" id="stamp"></span></div></div>')
    tabs = ('<nav class="tabbar" aria-label="Sections">'
            + f'<a href="index.html"{" class=on" if sec == "games" else ""}>{TAB_ICONS["games"]}Games</a>'
            + f'<a href="matchup.html"{" class=on" if sec == "matchup" else ""}>{TAB_ICONS["matchup"]}Matchup</a>'
            + f'<a href="ratings.html"{" class=on" if sec == "teams" else ""}>{TAB_ICONS["teams"]}Teams</a>'
            + f'<a href="index.html#saved">{TAB_ICONS["saved"]}Saved</a>'
            + f'<button type="button" id="more" aria-expanded="false" aria-controls="sheet"{" class=on" if sec in ("results", "research") else ""}>{TAB_ICONS["more"]}More</button></nav>'
            '<div class="scrim" id="scrim" hidden></div><div class="sheet" id="sheet" hidden role="dialog" aria-label="More pages">'
            '<a href="report.html">Results <span>›</span></a><a href="lines.html">Lines &amp; flags <span>›</span></a>'
            '<a href="playoff.html">Playoff odds <span>›</span></a><a href="method.html">How it works <span>›</span></a>'
            '<a href="v2.html">Model 2.0 <span>›</span></a><button class="row" type="button" id="theme2">Theme <span>Auto</span></button></div>')
    sub = "".join(f'<a href="{h}"{" class=on aria-current=page" if k == on or (k == "games" and on == "p") else ""}>{l}</a>'
                  for k, h, l in SUBNAV.get(sec, ()))
    return ('<a class="skip" href="#content">Skip to content</a><header class="top"><div class="in">'
            f'<a class="brand" href="index.html" aria-label="CFB Model home">{LOGO}CFB Model</a>'
            f'<nav aria-label="Sections">{links}</nav>'
            f'<div class="gs" role="search">{SEARCH_ICON}<input id="gq" type="search" placeholder="Search teams, games" autocomplete="off" '
            'aria-label="Search teams or games" aria-expanded="false" aria-controls="qres"><kbd>/</kbd><div class="qres" id="qres" hidden role="listbox"></div></div>'
            '<button class="theme" id="theme" type="button">Auto</button></div></header>'
            + status + tabs + '<div class="wrap"><main id="content" tabindex="-1">'
            + (f'<nav class="subnav" aria-label="In this section">{sub}</nav>' if sub else "")
            + (f'<div class="phead"><div class="pt"><div class="ovl" id="povl"></div><h1 id="ptitle">{title}</h1>'
               '<div class="sub" id="sub"></div></div><div class="pact" id="pact"></div></div>' if head else ""))


PAGE = r"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="robots" content="noindex,nofollow">
<meta name="theme-color" content="#101F32">
<meta http-equiv="Cache-Control" content="no-cache">
<title>__TITLE__ · CFB Model</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 26 26'%3E%3Crect width='26' height='26' rx='6' fill='%23AE490D'/%3E%3Cpath d='M6.2 19.8c-.9-5.6 2.6-11.6 8.9-13.3 1.8-.5 3.6-.5 4.9-.3.9 5.6-2.6 11.6-8.9 13.3-1.8.5-3.6.5-4.9.3z' fill='%23fff'/%3E%3C/svg%3E">
""" + FONTS + r"""
<script>try{var t=localStorage.getItem('theme');if(t==='light'||t==='dark')document.documentElement.dataset.theme=t;}catch(e){}</script>
<style>__CSS__</style></head><body>
__BODY__
<p class="note" id="foot"></p>
</main></div>
<script src="data.js?v=__VER__"></script>
__EXTRA__
<script>
__LEGACY_SHELL__
__SHELL__
</script>
<script>__SCRIPT__</script>
</body></html>"""

LEGACY_SHELL = r"""const D=window.DATA;
if(!D){document.querySelector('.wrap').insertAdjacentHTML('afterbegin','<div class="summary"><b>Data unavailable.</b> The latest update did not publish its data file. It should be back after the next scheduled run.</div>');throw new Error('data.js missing');}
const fmt=x=>x==null?'—':(Math.round(x*10)/10).toString();
const sgn=x=>{if(x==null)return '—';const r=Math.round(x*10)/10;return r===0?'0':(r>0?'+':'−')+Math.abs(r);};
const f2=x=>x==null?'—':x.toFixed(2);
const pct=x=>x==null?'—':Math.round(x*100)+'%';
const pct1=x=>x==null?'—':(x*100).toFixed(1)+'%';
const epa=x=>x==null?'—':(x>0?'+':x<0?'−':'')+Math.abs(x).toFixed(3);
const rec=r=>!r||(r.w+r.l+r.p)===0?'—':`<span class="nw">${r.w}–${r.l}</span>${r.p?`<wbr><span class="push nw">–${r.p}</span>`:''}`;
const sl=x=>x==null?'—':(x===0?'PK':(x>0?'+':'−')+Math.abs(x));
// The model's pick against a line, for every game. Spread lines are from the home team's view.
function spreadPick(g,lineVal,model){if(lineVal==null||model==null)return null;const e=lineVal-model;if(Math.abs(e)<0.05)return {none:true};
 const home=e>0;return {team:home?g.home:g.away,line:home?lineVal:-lineVal,side:home?'home':'away',edge:Math.abs(e)};}
function totalPick(lineVal,model){if(lineVal==null||model==null)return null;const e=model-lineVal;if(Math.abs(e)<0.05)return {none:true};
 return {side:e>0?'Over':'Under',line:lineVal,edge:Math.abs(e)};}
// Projected score that matches the model's spread and total exactly (away–home)
function projScore(g){const S=g.model_spread,T=g.model_total;if(S==null||T==null)return g.home_med==null?null:`${g.away_med}–${g.home_med}`;
 const h=(T-S)/2,a=(T+S)/2;let H=Math.round(h),A=Math.round(a);
 if(H===A&&Math.abs(S)>=0.05){if(S<0){H=Math.ceil(h);A=Math.floor(a);}else{H=Math.floor(h);A=Math.ceil(a);}if(H===A){if(S<0)H++;else A++;}}
 return `${A}–${H}`;}
const resPill=(v,label)=>v?`<span class="pill ${v==='win'?'p-good':v==='loss'?'p-bad':'p-acc'}">${label?label+' ':''}${v==='win'?'W':v==='loss'?'L':'Push'}</span>`:'';
const when=s=>new Date(s).toLocaleString('en-US',{timeZone:'America/Chicago',weekday:'short',hour:'numeric',minute:'2-digit'});
function line(home,away,s){if(s==null)return '—';if(s===0)return 'Pick';return s<0?`${home} −${Math.abs(s)}`:`${away} −${s}`;}
const wkName=w=>w==null?'—':(w>20?'Bowls':`Week ${w}`);
const gamesPlayed=t=>(D.schedule||[]).filter(r=>r[7]&&r[5]!=null&&(r[2]===t||r[3]===t)).length;
// 80% range of a team's rating: tau2 learned from how much bigger early-season misses are (see cfb_model.rating_uncertainty)
const ratingPM=t=>{const M=window.MODEL||{};if(!M.rating_tau2)return null;return 1.2816*Math.sqrt(M.rating_tau2/(gamesPlayed(t)+(M.lam||3)));};
const teamRecord=t=>{let w=0,l=0;for(const r of (D.schedule||[])){if(!r[7]||r[5]==null)continue;if(r[2]===t){r[5]>r[6]?w++:l++;}else if(r[3]===t){r[6]>r[5]?w++:l++;}}return `${w}–${l}`;};
// What the ratings reflect: preseason, or games through the latest completed week
const ratedThrough=()=>{const w=Math.max(0,...(D.schedule||[]).filter(r=>r[7]).map(r=>r[0]));return w>20?'ratings through bowl games':w?`ratings through ${wkName(w)} games`:'preseason ratings';};
const am=x=>x==null?'':(x>0?'+':'−')+Math.abs(Math.round(x));
// Freshness, shown on every page: when the model last ran and when the newest lines were fetched
// How long ago, from the moment the page is viewed
const ago=t=>{if(!t)return '';const h=(Date.now()-new Date(t))/36e5;return h<1/60?'just now':h<1?`${Math.round(h*60)} min ago`:h<48?`${Math.round(h)} h ago`:`${Math.round(h/24)} days ago`;};
const freshTxt=()=>{const f=t=>new Date(t).toLocaleString('en-US',{timeZone:'America/Chicago',weekday:'short',hour:'numeric',minute:'2-digit'});return `Model updated ${f(D.generated)} CT (${ago(D.generated)})`+(D.lines_updated?`, lines ${f(D.lines_updated)} (${ago(D.lines_updated)})`:'');};
// The worst American price at which a bet with win chance p (and push chance u) still breaks even
const beOdds=(p,u)=>{if(p==null||!(p>0))return null;const b=(1-p-(u||0))/p;if(!(b>0))return null;return b>=1?`+${Math.round(100*b)}`:`−${Math.round(100/b)}`;};
const RM=window.matchMedia&&matchMedia('(prefers-reduced-motion: reduce)').matches;
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
// Team color bar (colors from CollegeFootballData; grey when unknown)
const META=D.meta||{};
const sw=t=>{const m=META[t],c=m&&m.c&&/^#[0-9a-f]{6}$/i.test(m.c)?m.c:'';return `<i class="sw"${c?` style="--c:${c}"`:''} aria-hidden="true"></i>`;};
// Edge meter: a 10-yard strip; the shaded end zone starts at the 7-point bet line
const meter=(e,st)=>{if(e==null)return '';const v=Math.max(0,Math.min(10,e));const cls=st==='bet'?'m-bet':st==='caution'||st==='flag'?'m-flag':e>=4?'m-mid':'';
 return `<span class="meter ${cls}" aria-hidden="true"><i style="--v:${(v*10).toFixed(0)}%"></i></span>`;};
// Theme: follows the device unless set to light or dark here
(()=>{const b=document.getElementById('theme');if(!b)return;const R=document.documentElement,M=['auto','light','dark'],L={auto:'Auto',light:'Light',dark:'Dark'};
 const set=m=>{if(m==='auto')delete R.dataset.theme;else R.dataset.theme=m;try{m==='auto'?localStorage.removeItem('theme'):localStorage.setItem('theme',m);}catch(e){}
  b.textContent=L[m];b.title=`Color theme: ${L[m]}. Click to change.`;b.setAttribute('aria-label',`Color theme: ${L[m]}`);};
 b.onclick=()=>set(M[(M.indexOf(R.dataset.theme||'auto')+1)%3]);set(R.dataset.theme||'auto');})();
document.getElementById('foot').innerHTML=`Model run ${new Date(D.generated).toLocaleString('en-US',{timeZone:'America/Chicago',dateStyle:'medium',timeStyle:'short'})} CT · Data: CollegeFootballData.com (games, stats), The Odds API (lines), Open-Meteo (weather). Sportsbook lines are only used to grade and display picks, never as model inputs. For information only, not betting advice.`+(D.unmatched&&D.unmatched.length?` · Unmatched odds games: ${D.unmatched.length}`:'')+((D.health||{}).model_version?` · Model v${D.health.model_version}`:'')+((D.health||{}).build?` · build ${esc(D.health.build)}`:'');
(()=>{const h=(Date.now()-new Date(D.generated))/36e5;if(h>36)document.querySelector('.wrap').insertAdjacentHTML('afterbegin',`<div class="banner" role="status">This page hasn't updated in ${Math.round(h)} hours. The automatic update may have failed; check the Actions tab on GitHub.</div>`);})();
"""
SHELL = r"""
// ===== Shell (every page): date strip, team badges, search, watchlist, phone menu =====
const ICON={star:'<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3.6l2.6 5.3 5.9.86-4.27 4.15 1 5.87L12 17.02l-5.23 2.76 1-5.87L3.5 9.76l5.9-.86z" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/></svg>',
 chev:'<svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><path d="M6 3.5l4.5 4.5L6 12.5" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>'};
const ctShort=t=>new Date(t).toLocaleTimeString('en-US',{timeZone:'America/Chicago',hour:'numeric',minute:'2-digit'});
const ctDay=t=>new Date(t).toLocaleDateString('en-US',{timeZone:'America/Chicago',weekday:'short',month:'short',day:'numeric'});
(()=>{const el=document.getElementById('stamp');if(!el||!D.generated)return;
 const d=new Date(D.generated).toLocaleDateString('en-US',{timeZone:'America/Chicago',month:'short',day:'numeric',year:'numeric'});
 el.innerHTML=`${d} <span aria-hidden="true">/</span> Model <b>${ctShort(D.generated)}</b>${D.lines_updated?` <span aria-hidden="true">/</span> Lines <b>${ctShort(D.lines_updated)}</b>`:''} CT`;})();
// Team colors and short names (CollegeFootballData), with readable text on every badge
const HEX=/^#[0-9a-f]{6}$/i;
const fgFor=hex=>{if(!HEX.test(hex||''))return '#fff';const n=parseInt(hex.slice(1),16),L=x=>(x/=255)<=.03928?x/12.92:((x+.055)/1.055)**2.4;
 const lum=.2126*L(n>>16)+.7152*L((n>>8)&255)+.0722*L(n&255);return lum>.42?'#14202f':'#fff';};
const tcol=t=>{const m=META[t]||{};const ok=c=>HEX.test(c||'')&&!/^#(ffffff|fefefe|f{3}f{3})$/i.test(c);return ok(m.c)?m.c:ok(m.c2)?m.c2:'#5b6676';};
const tcol2=t=>{const m=META[t]||{};return HEX.test(m.c2||'')?m.c2:tcol(t);};
const abbr=t=>{const m=META[t]||{};const a=(m.ab||'').trim();return (a||t.replace(/[^A-Za-z ]/g,'').split(/\s+/).map(w=>w[0]).join('')||t).toUpperCase().slice(0,5);};
const badge=(t,cls='')=>{const c=tcol(t);return `<span class="bdg ${cls}" style="--c:${c};--fg:${fgFor(c)}" aria-hidden="true">${esc(abbr(t))}</span>`;};
const tlink=t=>`team.html#${encodeURIComponent(t)}`;
const TRANK=Object.fromEntries((D.teams||[]).map((t,i)=>[t.team,i+1]));
// Watchlist: kept in this browser only, no account
const WL=(()=>{let s={t:[],g:[]};try{const x=JSON.parse(localStorage.getItem('cfb-watch')||'{}');if(Array.isArray(x.t))s.t=x.t.map(String);if(Array.isArray(x.g))s.g=x.g.map(String);}catch(e){}
 const save=()=>{try{localStorage.setItem('cfb-watch',JSON.stringify(s));}catch(e){}};
 return {has:(k,v)=>s[k].includes(String(v)),list:k=>s[k].slice(),
  toggle:(k,v)=>{v=String(v);const i=s[k].indexOf(v);if(i>=0)s[k].splice(i,1);else s[k].push(v);save();document.dispatchEvent(new CustomEvent('watch'));return i<0;}};})();
const starBtn=(k,v,label)=>`<button class="star" type="button" data-w="${k}" data-v="${esc(v)}" aria-pressed="${WL.has(k,v)}" aria-label="${esc(label)}" title="${esc(label)}">${ICON.star}</button>`;
document.addEventListener('click',e=>{const b=e.target.closest('.star[data-w]');if(!b)return;e.preventDefault();
 const on=WL.toggle(b.dataset.w,b.dataset.v);document.querySelectorAll('.star[data-w]').forEach(x=>{if(x.dataset.w===b.dataset.w&&x.dataset.v===b.dataset.v)x.setAttribute('aria-pressed',on);});});
// Search any team or game from the top bar ("/" jumps to it)
(()=>{const inp=document.getElementById('gq'),box=document.getElementById('qres');if(!inp||!box)return;
 const teams=(D.teams||[]).map((t,i)=>({name:t.team,sub:`#${i+1}${t.conf?' · '+t.conf:''}`,href:tlink(t.team),b:[t.team]}));
 const games=(D.games||[]).map(g=>({name:`${g.away} ${g.neutral?'vs':'at'} ${g.home}`,sub:g.completed?`Final ${g.away_pts}–${g.home_pts}`:ctDay(g.start),href:`index.html#g${g.game_id}`,b:[g.away,g.home]}));
 let sel=0,items=[];
 const mark=()=>box.querySelectorAll('a').forEach(a=>a.classList.toggle('on',+a.dataset.i===sel));
 const draw=()=>{const q=inp.value.trim().toLowerCase();if(!q){box.hidden=true;inp.setAttribute('aria-expanded','false');return;}
  const score=x=>{const n=x.name.toLowerCase(),i=n.indexOf(q);return i<0?-1:(i===0?0:n[i-1]===' '?1:2);};
  const tm=teams.filter(x=>score(x)>=0).sort((a,b)=>score(a)-score(b)||TRANK[a.name]-TRANK[b.name]).slice(0,6);
  const gm=games.filter(x=>score(x)>=0).slice(0,5);items=[...tm,...gm];sel=0;
  const row=(x,i)=>`<a href="${x.href}" data-i="${i}" role="option">${x.b.map(t=>badge(t)).join('')}<span>${esc(x.name)}</span><span class="when">${esc(x.sub)}</span></a>`;
  box.innerHTML=items.length?(tm.length?'<div class="cap">Teams</div>'+tm.map((x,i)=>row(x,i)).join(''):'')+(gm.length?'<div class="cap">Games</div>'+gm.map((x,j)=>row(x,tm.length+j)).join(''):''):'<div class="empty">No team or game matches.</div>';
  mark();box.hidden=false;inp.setAttribute('aria-expanded','true');};
 inp.addEventListener('input',draw);inp.addEventListener('focus',draw);
 inp.addEventListener('keydown',e=>{if(e.key==='ArrowDown'){sel=Math.min(sel+1,items.length-1);mark();e.preventDefault();}
  else if(e.key==='ArrowUp'){sel=Math.max(sel-1,0);mark();e.preventDefault();}
  else if(e.key==='Enter'&&items[sel]){e.preventDefault();box.hidden=true;inp.blur();location.href=items[sel].href;}
  else if(e.key==='Escape'){box.hidden=true;inp.blur();}});
 box.addEventListener('click',()=>{box.hidden=true;inp.value='';});
 document.addEventListener('click',e=>{if(!e.target.closest('.gs'))box.hidden=true;});
 document.addEventListener('keydown',e=>{if(e.key==='/'&&!/^(input|textarea|select)$/i.test((document.activeElement||{}).tagName||'')){e.preventDefault();inp.focus();}});})();
// Phone menu ("More") and its theme switch
(()=>{const b=document.getElementById('more'),s=document.getElementById('sheet'),c=document.getElementById('scrim');if(!b||!s)return;
 const open=v=>{s.hidden=!v;c.hidden=!v;b.setAttribute('aria-expanded',String(v));if(v)(s.querySelector('a,button')||s).focus();};
 b.onclick=()=>open(s.hidden);c.onclick=()=>open(false);document.addEventListener('keydown',e=>{if(e.key==='Escape'&&!s.hidden)open(false);});
 const t2=document.getElementById('theme2'),t1=document.getElementById('theme');
 if(t2&&t1){const sync=()=>{t2.querySelector('span').textContent=t1.textContent;};sync();t2.onclick=()=>{t1.click();sync();};}})();
const winPct=p=>p==null?'—':p>0.995?'>99%':p<0.005?'<1%':pct(p);
"""
PAGE = PAGE.replace("__LEGACY_SHELL__", LEGACY_SHELL).replace("__SHELL__", SHELL)


def page(body, js, title, ver="0", extra=""):
    """A complete page: the frame, a page body (starting with NAV) and its script. `extra` adds script tags
    (model.js, v2data.js) that load after data.js and before the page script."""
    return (PAGE.replace("__CSS__", CSS).replace("__EXTRA__", extra.replace("__VER__", ver)).replace("__VER__", ver)
            .replace("__BODY__", body).replace("__SCRIPT__", js).replace("__TITLE__", title))


MODEL_JS = '<script src="model.js?v=__VER__"></script>'
V2_JS = '<script src="v2data.js?v=__VER__"></script>'

# The shared model formula (identical to the weekly projections); used by Matchup, team pages and the bracket
MODEL_FN = r"""
// Same formula as the weekly predictions: expected stat for each side, then the points conversion
function sideX(f,side,h){const MD=window.MODEL||{};const g=k=>f[k+'_'+side];const P=g('p'),Q=g('q'),S=g('s'),z=v=>v==null||isNaN(v)?0:v;
 const cols=[1,P,P*Q,P*S,h];
 for(const grp of MD.groups||[]){if(grp==='score')cols.push(z(g('r')));
  if(grp==='pbp')cols.push(z(g('d'))*P/10,z(g('fn')),z(g('fp')));}
 return cols;}
function project(home,away,neutral){const h=neutral?0:1,f={};const MD=window.MODEL||{};
 for(const [k,m] of Object.entries(MD.metrics||{})){
  const o=t=>m.off[t]??0,d=t=>m.deff[t]??0;
  f[k+'_h']=m.mu+o(home)+d(away)+m.hfa*h;f[k+'_a']=m.mu+o(away)+d(home)-m.hfa*h;}
 const dot=x=>x.reduce((a,v,i)=>a+v*MD.conv[i],0);
 let ph=dot(sideX(f,'h',h)),pa=dot(sideX(f,'a',-h));
 const tm=MD.total_model;  // optional separate totals model (matches the weekly predictions when switched on)
 if(tm&&tm.beta){const P=f.p_h+f.p_a,PQ=f.p_h*f.q_h+f.p_a*f.q_a,PS=f.p_h*f.s_h+f.p_a*f.s_a,R=(f.r_h||0)+(f.r_a||0);
  const th=MD.tiers[home],ta=MD.tiers[away];const x=[1,P,PQ,PS,R,(th==='P4'&&ta==='P4')?1:0,(th==='FCS'||ta==='FCS')?1:0];
  let t=x.reduce((acc,v,i)=>acc+v*tm.beta[i],0);if(tm.recal)t=tm.recal[0]+tm.recal[1]*t;const m=ph-pa;ph=(t+m)/2;pa=(t-m)/2;}
 // Service-academy correction, same as the weekly projections
 const ac=MD.academy||{};if(ac.n&&ac.teams){const ah=ac.teams.includes(home),aa=ac.teams.includes(away);
  if(ah||aa){const m=ac.margin*((ah?1:0)-(aa?1:0)),t=ac.total;ph+=(m+t)/2;pa+=(t-m)/2;}}
 return {ph,pa};}
const Phi=x=>{const t=1/(1+0.2316419*Math.abs(x)),d=0.3989423*Math.exp(-x*x/2),p=d*t*(0.3193815+t*(-0.3565638+t*(1.781478+t*(-1.821256+t*1.330274))));return x>0?1-p:p;};
// Win chance from a projected margin, using how far off past predictions have been (normal approximation)
const winP=m=>Phi(m/((window.MODEL||{}).margin_sd||16));
// Fair (no-vig) American odds for a win chance
const fairOdds=p=>{p=Math.min(Math.max(p,0.005),0.995);return p>=0.5?`−${Math.round(100*p/(1-p))}`:`+${Math.round(100*(1-p)/p)}`;};
const known=t=>!!((window.MODEL||{}).tiers&&t in window.MODEL.tiers);
const pc=p=>p>0.995?'>99%':p<0.005?'<1%':Math.round(p*100)+'%';
"""
BRACKET_FN = r"""
// ===== Playoff bracket odds (exact, no simulation) =====
// D.playoff: every College Football Playoff game in the schedule, with seeds. The 12-team bracket is fixed by seed:
// first round 5v12, 6v11, 7v10, 8v9 at the higher seed; quarterfinals 1, 4, 3, 2 against those winners;
// semifinals (1/8/9 vs 4/5/12) and (2/7/10 vs 3/6/11); then the final. Games still to be played use this
// week's projection when one exists, otherwise the same formula at a neutral site.
function bracketOdds(forced){forced=forced||{};
 const P=D.playoff||[];if(P.length<4||!window.MODEL||!MODEL.conv)return null;
 const seed={};for(const g of P){if(g.home&&g.hs)seed[g.hs]=g.home;if(g.away&&g.as)seed[g.as]=g.away;}
 for(let s=1;s<=12;s++)if(!seed[s])return null; // the whole field must be known, or the odds would be wrong
 const played={};for(const g of P){if(g.completed&&g.hp!=null&&g.ap!=null){played[[g.home,g.away].sort().join('|')]=g.hp>g.ap?g.home:g.away;}}
 const pk=(a,b)=>[a,b].sort().join('|'),occurs=new Set();
 const wp=(a,b)=>{const k=pk(a,b);if(k in played)return played[k]===a?1:0;if(k in forced)return forced[k]===a?1:0;
  const g=(D.games||[]).find(x=>!x.completed&&x.p_home_win!=null&&((x.home===a&&x.away===b)||(x.home===b&&x.away===a)));
  if(g)return g.home===a?g.p_home_win:1-g.p_home_win;
  const r=project(a,b,true);return winP(r.ph-r.pa);};
 const one=s=>seed[s]?{[seed[s]]:1}:{};
 const meet=(A,B)=>{const o={};for(const a in A)for(const b in B){const p=A[a]*B[b];if(p<=0)continue;occurs.add(pk(a,b));const w=wp(a,b);o[a]=(o[a]||0)+p*w;o[b]=(o[b]||0)+p*(1-w);}return o;};
 const fr={5:meet(one(5),one(12)),6:meet(one(6),one(11)),7:meet(one(7),one(10)),8:meet(one(8),one(9))};
 const qf={1:meet(one(1),fr[8]),4:meet(one(4),fr[5]),3:meet(one(3),fr[6]),2:meet(one(2),fr[7])};
 const sf={a:meet(qf[1],qf[4]),b:meet(qf[2],qf[3])};
 const fin=meet(sf.a,sf.b);
 const teams=Object.values(seed);const sOf=Object.fromEntries(Object.entries(seed).map(([s,t])=>[t,+s]));
 const rows=teams.map(t=>({team:t,seed:sOf[t],qf:(qf[1][t]||0)+(qf[2][t]||0)+(qf[3][t]||0)+(qf[4][t]||0),
  semi:(sf.a[t]||0)+(sf.b[t]||0),title:fin[t]||0,
  alive:sOf[t]<=4||Object.values(fr).some(d=>(d[t]||0)>0)})).sort((a,b)=>b.title-a.title||a.seed-b.seed);
 // the likeliest title games: the two halves of the bracket never meet before the final
 const finals=[];for(const a in sf.a)for(const b in sf.b){const p=sf.a[a]*sf.b[b];if(p>0)finals.push({a,b,p,pa:wp(a,b)});}
 finals.sort((x,y)=>y.p-x.p);
 return {seed,fr,qf,sf,fin,rows,wp,pk,played,occurs,finals,title:rows.filter(r=>r.title>0).map(r=>({team:r.team,p:r.title}))};}
window.BRACKET=(()=>{try{return bracketOdds();}catch(e){console.log('bracket',e);return null;}})();
"""

GAMES_BODY = NAV("games", "Games") + r"""
<div class="ins" id="ins"></div>
<div class="fbar" id="fbar"></div>
<div class="board"><div class="glist" id="glist"></div><aside class="side" id="side" aria-live="polite" aria-label="Selected game"></aside></div>
<details class="help" style="margin-top:18px"><summary>How to read this page</summary><ul>
<li><b>Proj.</b> is the model's projected score, rounded so it matches its spread and total. <b>Win %</b> is each team's chance to win. <b>Model spread</b> is the model's own number, never the sportsbooks'.</li>
<li><b>Simple</b> shows the essentials. <b>Advanced</b> adds the 80% range of the final margin, Model 2.0's number and the weather. <b>Market</b> adds the sportsbooks' line, the gap to the model and how the line moved. The full betting view, with every book and the review flags, is on <a href="lines.html">Lines &amp; flags</a>.</li>
<li><b>Review flags</b> are games where the model and the market are 7+ points apart. Bets are suspended, so they are tracked on paper only.</li>
<li><b>Who moved?</b> compares the model's first and latest numbers with the market's, read from one team's side. The first readings can come from different times.</li>
<li>Tap the star on a game, or follow a team on its page, to build a watchlist. It's saved in this browser only.</li></ul></details>
"""
GAMES_JS = r"""
const V2G=Object.fromEntries(((window.V2||{}).games||[]).map(v=>[v.game_id,v]));
const ALLG=(D.games||[]).slice().sort((a,b)=>new Date(a.start)-new Date(b.start));
const isPost=D.week!=null&&D.week>20;
document.getElementById('povl').textContent=`${D.season} season · ${isPost?'Bowl season':'Week '+D.week}`;
document.getElementById('ptitle').textContent=isPost?'Bowl games':`Week ${D.week} games`;
const upc=ALLG.filter(g=>!g.completed);
document.getElementById('sub').innerHTML=`${upc.length} game${upc.length===1?'':'s'} to play${ALLG.length>upc.length?` · ${ALLG.length-upc.length} final`:''} · Central time`;
// ---- small helpers ----
const s1=x=>x==null?'—':(Math.abs(x)<0.05?'0.0':(x>0?'+':'−')+Math.abs(x).toFixed(1));
const shortT=t=>t.length>17&&(META[t]||{}).ab?(META[t].ab):t;
function projPts(g){const S=g.model_spread,T=g.model_total;if(S==null||T==null)return g.home_med==null?null:[g.away_med,g.home_med];
 const h=(T-S)/2,a=(T+S)/2;let H=Math.round(h),A=Math.round(a);
 if(H===A&&Math.abs(S)>=0.05){if(S<0){H=Math.ceil(h);A=Math.floor(a);}else{H=Math.floor(h);A=Math.ceil(a);}if(H===A){if(S<0)H++;else A++;}}
 return [A,H];}
const favOf=g=>g.model_spread==null?null:(g.model_spread<0?g.home:g.model_spread>0?g.away:null);
const sprTxt=(g,s)=>{if(s==null)return '—';if(Math.abs(s)<0.05)return 'Pick’em';return `${esc(shortT(s<0?g.home:g.away))} −${Math.abs(s).toFixed(1)}`;};
const lineTxt=(g,s)=>{if(s==null)return '—';if(s===0)return 'Pick’em';return `${esc(shortT(s<0?g.home:g.away))} −${Math.abs(s)}`;};
const wpH=g=>g.p_home_win;
const isWatch=g=>WL.has('g',g.game_id)||WL.has('t',g.home)||WL.has('t',g.away);
const isToss=g=>!g.completed&&g.p_home_win!=null&&Math.abs(g.p_home_win-0.5)<=0.1;
const isFlag=g=>!g.completed&&!!(g.spread_flag||g.total_flag);
const v2Of=g=>V2G[g.game_id];
const mGap=g=>{const m=g.market||{};return m.spread==null||g.model_spread==null?null:Math.abs(m.spread-g.model_spread);};
const venueTxt=g=>g.neutral?'Neutral site':`at ${esc(g.home)}`;
// ---- view mode, filters ----
let mode='simple';try{mode=localStorage.getItem('cfb-view')||'simple';}catch(e){}
if(!['simple','advanced','market'].includes(mode))mode='simple';
let filt=location.hash==='#saved'?'watch':'all',conf='',sortBy='time',dayF='';
const pact=document.getElementById('pact');
pact.innerHTML=`<div class="seg" role="group" aria-label="View">${[['simple','Simple'],['advanced','Advanced'],['market','Market']].map(([k,l])=>`<button type="button" data-m="${k}" class="${mode===k?'on':''}" aria-pressed="${mode===k}">${l}</button>`).join('')}</div>`;
pact.querySelectorAll('[data-m]').forEach(b=>b.onclick=()=>{mode=b.dataset.m;try{localStorage.setItem('cfb-view',mode);}catch(e){}pact.querySelectorAll('[data-m]').forEach(x=>{x.classList.toggle('on',x===b);x.setAttribute('aria-pressed',x===b);});draw();});
const confs=[...new Set(ALLG.flatMap(g=>[g.home_conf,g.away_conf]).filter(Boolean))].sort();
const days=[...new Set(upc.map(g=>ctDay(g.start)))];
function drawFilters(){
 const n=k=>ALLG.filter(k).length;
 const F=[['all','All games',ALLG.length],['watch','Watchlist',n(isWatch)],['toss','Toss-ups',n(isToss)],['flags','Review flags',n(isFlag)]];
 document.getElementById('fbar').innerHTML=F.map(([k,l,c])=>`<button type="button" class="chip${filt===k?' on':''}" data-f="${k}" aria-pressed="${filt===k}">${l}<span class="n">${c}</span></button>`).join('')+
 `<select class="chip" id="conf" aria-label="Conference"><option value="">All conferences</option><option value="P4"${conf==='P4'?' selected':''}>Power 4</option><option value="G5"${conf==='G5'?' selected':''}>Group of 5</option>${confs.map(c=>`<option${conf===c?' selected':''}>${esc(c)}</option>`).join('')}</select>`+
 (days.length>1?`<select class="chip" id="dayf" aria-label="Day"><option value="">Every day</option>${days.map(d=>`<option${dayF===d?' selected':''}>${esc(d)}</option>`).join('')}</select>`:'')+
 `<span class="sp"></span><select class="chip" id="sortf" aria-label="Sort"><option value="time">Sort by kickoff</option><option value="close">Closest games first</option><option value="fav">Biggest favorites first</option><option value="v2">Models disagree most</option><option value="gap">Biggest gap to the market</option></select>`;
 const fb=document.getElementById('fbar');
 fb.querySelectorAll('[data-f]').forEach(b=>b.onclick=()=>{filt=b.dataset.f;drawFilters();draw();});
 fb.querySelector('#conf').onchange=e=>{conf=e.target.value;draw();};
 const df=fb.querySelector('#dayf');if(df)df.onchange=e=>{dayF=e.target.value;draw();};
 const sf=fb.querySelector('#sortf');sf.value=sortBy;sf.onchange=e=>{sortBy=e.target.value;draw();};}
function keep(g){
 if(filt==='watch'&&!isWatch(g))return false;if(filt==='toss'&&!isToss(g))return false;if(filt==='flags'&&!isFlag(g))return false;
 if(conf==='P4'&&g.home_tier!=='P4'&&g.away_tier!=='P4')return false;if(conf==='G5'&&g.home_tier!=='G5'&&g.away_tier!=='G5')return false;
 if(conf&&conf!=='P4'&&conf!=='G5'&&g.home_conf!==conf&&g.away_conf!==conf)return false;
 if(dayF&&ctDay(g.start)!==dayF)return false;return true;}
const SORT={time:(a,b)=>new Date(a.start)-new Date(b.start),close:(a,b)=>Math.abs(a.model_spread??99)-Math.abs(b.model_spread??99),
 fav:(a,b)=>Math.abs(b.model_spread??0)-Math.abs(a.model_spread??0),
 v2:(a,b)=>{const d=g=>{const v=v2Of(g);return v&&g.model_spread!=null?Math.abs(-v.margin-g.model_spread):-1;};return d(b)-d(a);},
 gap:(a,b)=>(mGap(b)??-1)-(mGap(a)??-1)};
// ---- one game row ----
function row(g){
 const pp=projPts(g),fin=g.completed&&g.home_pts!=null,fav=favOf(g),p=wpH(g);
 const tl=(t,home)=>{const r=TRANK[t];const isFav=fin?(home?g.home_pts>g.away_pts:g.away_pts>g.home_pts):t===fav;
  return `<div class="tl${isFav?' fav':''}">${badge(t)}<span class="nm"><a href="${tlink(t)}">${esc(t)}</a>${r?` <span class="rk">#${r}</span>`:''}</span></div>`;};
 const pts=fin?[g.away_pts,g.home_pts]:pp;
 const wa=p==null?null:1-p,wh=p;
 const wc=(w,isFav)=>w==null?'':`<span class="wpc${isFav?' fav':''}">${fin?'':''}${winPct(w)}</span>`;
 let ms;
 if(fin){const mf=favOf(g),won=g.home_pts>g.away_pts?g.home:g.away;const ok=mf?mf===won:null;
  ms=`<div class="ms"><span>Final<span class="sub2">model had ${sprTxt(g,g.model_spread)}${ok==null?'':ok?' ✓':' ✗'}</span></span></div>`;}
 else ms=`<div class="ms"><span>${sprTxt(g,g.model_spread)}<span class="sub2">total ${fmt(g.model_total)}</span></span><span class="chev">${ICON.chev}</span></div>`;
 const v=v2Of(g),m=g.market||{};
 const adv=`<div class="xr adv"><span>80% range <b>${marginRng(g)}</b></span>${v?`<span>Model 2.0 <b>${sprTxt(g,-v.margin)}</b> · ${winPct(v.p_home>=0.5?v.p_home:1-v.p_home)} ${esc(shortT(v.p_home>=0.5?g.home:g.away))}</span>`:''}${g.weather&&g.weather.wind!=null&&!g.weather.dome?`<span>${Math.round(g.weather.temp)}°F, wind ${Math.round(g.weather.wind)} mph</span>`:g.weather&&g.weather.dome?'<span>Dome</span>':''}</div>`;
 const gp=mGap(g);
 const mk=`<div class="xr mkt"><span>Line <b>${lineTxt(g,m.spread)}</b> · ${m.total!=null?'O/U <b>'+m.total+'</b>':'no total'}</span>${gp!=null?`<span>Gap to model <b class="${gp>=7?'down':''}">${gp.toFixed(1)} pts</b></span>`:''}${m.open_spread!=null&&m.spread!=null&&m.open_spread!==m.spread?`<span>Moved from ${lineTxt(g,m.open_spread)}</span>`:''}${isFlag(g)?'<span class="pill p-warn">Review flag</span>':''}</div>`;
 return `<div class="gm" id="g${g.game_id}" data-id="${g.game_id}" tabindex="0" role="button" aria-label="${esc(g.away)} ${g.neutral?'vs':'at'} ${esc(g.home)}: open details">
 <div class="time">${fin?'<span class="fin">Final</span>':ctShort(g.start)}<span class="when">${g.neutral?'Neutral':''}${g.started&&!fin?' · Live':''}</span></div>
 <div class="teams">${tl(g.away,false)}${tl(g.home,true)}</div>
 <div class="col">${pts?`<span class="pts">${pts[0]}</span><span class="pts">${pts[1]}</span>`:'<span>—</span><span>—</span>'}</div>
 <div class="col">${wc(wa,!fin&&wa>0.5)}${wc(wh,!fin&&wh>=0.5)}</div>
 ${ms}<div class="stb">${starBtn('g',g.game_id,'Add this game to your watchlist')}</div>${adv}${mk}</div>`;}
function marginRng(g){if(!g.range80)return '—';const s=m=>Math.abs(m)<0.5?'tie':(m>0?`${esc(shortT(g.home))} +${Math.round(m)}`:`${esc(shortT(g.away))} +${Math.round(-m)}`);return `${s(g.range80[0])} to ${s(g.range80[1])}`;}
// ---- "Who moved?" panel ----
function mvChart(g,T,toT){
 const m=g.market||{},hs=(m.history||[]).filter(x=>x.spread!=null).map(x=>({t:+new Date(x.ts),v:toT(x.spread)}));
 let ms=(g.track||[]).filter(x=>x.ms!=null).map(x=>({t:+new Date(x.ts),v:toT(x.ms)}));
 if(ms.length<2&&g.first_model){ms=[{t:+new Date(g.first_model.ts),v:toT(g.first_model.spread)},{t:+new Date(g.updated||D.generated),v:toT(g.model_spread)}];}
 if(hs.length<2&&ms.length<2)return '';
 const all=[...hs,...ms];const t0=Math.min(...all.map(x=>x.t)),t1=Math.max(...all.map(x=>x.t),t0+1);
 const lo=Math.min(...all.map(x=>x.v))-1,hi=Math.max(...all.map(x=>x.v))+1;
 const Wd=320,H=120,X=t=>34+(Wd-44)*(t-t0)/(t1-t0),Y=v=>10+(H-34)*(v-lo)/(hi-lo||1);  // more negative (more favored) is higher
 const step=a=>a.map((x,i)=>i?`H${X(x.t).toFixed(1)}V${Y(x.v).toFixed(1)}`:`M${X(x.t).toFixed(1)},${Y(x.v).toFixed(1)}`).join('')+(a.length?`H${X(t1).toFixed(1)}`:'');
 const ticks=[Math.ceil(lo),Math.floor(hi)].filter((v,i,a)=>a.indexOf(v)===i);
 return `<div class="mvchart"><svg viewBox="0 0 ${Wd} ${H}" role="img" aria-label="${esc(T)} spread over time, model and market">
 ${ticks.map(v=>`<line x1="34" x2="${Wd-10}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--line)"/><text x="30" y="${Y(v)+4}" text-anchor="end" font-size="10" fill="var(--faint)">${v>0?'+':v<0?'−':''}${Math.abs(v)}</text>`).join('')}
 ${hs.length?`<path d="${step(hs)}" fill="none" stroke="var(--series2)" stroke-width="2"/>`:''}
 ${ms.length?`<path d="${step(ms)}" fill="none" stroke="var(--acc)" stroke-width="2.5"/>`:''}
 <text x="34" y="${H-6}" font-size="10" fill="var(--faint)">${ctDay(t0)}</text><text x="${Wd-10}" y="${H-6}" font-size="10" text-anchor="end" fill="var(--faint)">${ctDay(t1)}</text></svg>
 <div class="legend" style="margin:4px 0 0"><span><i class="dot"></i>Model</span><span><i class="dot" style="background:var(--series2)"></i>Market (middle of the books)</span></div></div>`;}
function panel(g){
 if(!g)return `<div class="panel"><div class="ovl">Who moved?</div><p>Pick any game to see how the model and the market have moved this week.</p></div>`;
 const m=g.market||{},pp=projPts(g),fin=g.completed&&g.home_pts!=null;
 // Read every spread from one team's side: the team the market favors (else the model's favorite)
 const ref=m.spread!=null?m.spread:g.model_spread;const T=ref!=null&&ref>0?g.away:g.home;const toT=s=>s==null?null:(T===g.home?s:-s);
 const fm=g.first_model,mh=(m.history||[]).filter(x=>x.spread!=null);
 const mf=mh.length?mh[0]:(m.open_spread!=null?{spread:m.open_spread,ts:m.first_ts}:null);
 const rows=[['Model',fm?toT(fm.spread):null,toT(g.model_spread),fm&&fm.ts],['Market',mf?toT(mf.spread):null,toT(m.spread),mf&&mf.ts]];
 const cell=v=>v==null?'—':(Math.abs(v)<0.05?'PK':(v>0?'+':'−')+Math.abs(v).toFixed(1));
 const gap=mGap(g);
 const dM=fm?toT(g.model_spread)-toT(fm.spread):null,dK=mf&&m.spread!=null?toT(m.spread)-toT(mf.spread):null;
 const mv=(d,who)=>d==null?'':Math.abs(d)<0.05?`${who} hasn't moved.`:`${who} moved ${Math.abs(d).toFixed(1)} point${Math.abs(d)>=1.05||Math.abs(d)<0.95?'s':''} ${d<0?'toward':'away from'} ${esc(T)}.`;
 const diffT=fm&&mf&&Math.abs(new Date(fm.ts)-new Date(mf.ts))>36e5;
 const v=v2Of(g);const wpS=(p,home)=>p==null?'—':`${winPct(p>=0.5?p:1-p)} ${esc(shortT(p>=0.5?g.home:g.away))}`;
 const fz=g.freeze||{};const fzr=Object.keys(fz).sort((a,b)=>b-a).map(k=>{const x=fz[k];return `<div class="kv"><span>${k==='1'?'Last hour':k+' h before'}<span class="when" style="display:inline"> · taken ${x.lead_h} h out</span></span><span>${sprTxt(g,x.model_spread)} · ${fmt(x.model_total)}</span></div>`;}).join('');
 const ah=g.neutral?'vs':'at';
 return `<div class="panel">
 <div class="ovl">${isWatch(g)?'Watchlist':'Selected game'} / ${esc(ctDay(g.start))} ${esc(ctShort(g.start))}</div>
 <h3>${esc(g.away)} ${ah} ${esc(g.home)}</h3>
 <div class="when">${venueTxt(g)}${fin?` · Final ${g.away_pts}–${g.home_pts}`:''}</div>
 ${pp?`<div class="sc"><span class="num" style="font-size:30px;font-weight:700">${pp[0]}–${pp[1]}</span><span class="when">projected${fin?'':' · '+wpS(g.p_home_win)}</span></div>
 <div class="wbar2" aria-hidden="true"><span style="width:${((1-(g.p_home_win??.5))*100).toFixed(1)}%;background:${tcol(g.away)}"></span><span style="width:${((g.p_home_win??.5)*100).toFixed(1)}%;background:${tcol(g.home)}"></span></div>`:''}
 <h4 style="margin:16px 0 0">Who moved?</h4><div class="when">${esc(T)} spread, in points</div>
 <table class="wm"><thead><tr><th>Source</th><th>First</th><th>Latest</th></tr></thead><tbody>${rows.map(r=>`<tr><td>${r[0]}${r[3]?`<div class="when">${esc(ctDay(r[3]))}</div>`:''}</td><td>${cell(r[1])}</td><td>${cell(r[2])}</td></tr>`).join('')}</tbody></table>
 ${gap!=null?`<div class="gap"><b>${gap.toFixed(1)}</b><span class="when">pts current gap${gap>=7?' · 7+ = review flag':''}</span></div>`:'<div class="when">No market line yet.</div>'}
 <p>${[mv(dK,'The market'),mv(dM,'The model')].filter(Boolean).join(' ')}${diffT?' First readings were taken at different times.':''}${isFlag(g)?' This gap is a review flag: bets are suspended, so it is tracked on paper only.':''}</p>
 ${mvChart(g,T,toT)}
 ${m.total!=null||g.model_total!=null?`<div class="kv" style="margin-top:8px"><span>Total: model · market</span><span>${fmt(g.model_total)} · ${m.total??'—'}</span></div>`:''}
 ${v?`<h4 style="margin:14px 0 4px">Two models</h4><div class="kv"><span>Current model</span><span>${sprTxt(g,g.model_spread)} · ${wpS(g.p_home_win)}</span></div><div class="kv"><span>Model 2.0 <span class="when" style="display:inline">research</span></span><span>${sprTxt(g,-v.margin)} · ${wpS(v.p_home)}</span></div>${inside(g,v)}`:''}
 ${fzr?`<div class="fz"><h4 style="margin:14px 0 4px">Frozen forecasts</h4>${fzr}</div>`:''}
 <div class="lks"><a class="lk" href="lines.html#g${g.game_id}">Full game details ${ICON.chev}</a><a class="lk" href="matchup.html#${encodeURIComponent(g.away)}|${encodeURIComponent(g.home)}|${g.neutral?0:2}">Matchup ${ICON.chev}</a></div></div>`;}
// Model 2.0's parts: each model's number for this game and the weight Model 2.0 gives it
const V2NAMES={bayes:'Bayesian ratings',poss:'Possession model',matchup:'Matchup model',personnel:'Personnel model',ml:'Machine learning',v1:'Current model (as an input)'};
function inside(g,v){const c=v.comp||{},W=((window.V2||{}).weights||{}).margin;const w=W&&W.w||{};const ks=Object.keys(V2NAMES).filter(k=>c[k]);if(!ks.length)return '';
 const ag={strong:'agree closely',moderate:'roughly agree',weak:'disagree'}[v.agree]||'';
 return `<details class="insd"><summary>Inside Model 2.0 <span class="when">${ks.length} models</span></summary>
 <div class="kv when" style="font-size:12px"><span>Model</span><span>Spread · total · weight</span></div>
 ${ks.map(k=>`<div class="kv"><span>${V2NAMES[k]}</span><span>${sprTxt(g,-c[k][0])} · ${fmt(c[k][1])} <span class="when" style="display:inline">${w['m_'+k]!=null?Math.round(w['m_'+k]*100)+'%':'—'}</span></span></div>`).join('')}
 <p class="when" style="margin:6px 0 0">${ag?`The five new models ${ag} here (spread ${fmt(v.models_sd)} pts). `:''}Weights are for the spread, set on past seasons; how much the models agree hasn't predicted accuracy so far, so it isn't a confidence signal.</p></details>`;}
// ---- insight cards ----
function insights(){
 const out=[],u=upc.filter(g=>g.model_spread!=null);
 const it=(g,r,t)=>`<a class="it" href="#g${g.game_id}" data-sel="${g.game_id}">${badge(g.away)}${badge(g.home)}<span class="t">${t||esc(g.away)+' – '+esc(g.home)}</span><span class="r">${r}</span></a>`;
 if(window.BRACKET&&BRACKET.title&&BRACKET.title.length){out.push(`<div class="panel"><h3>Title odds <a href="playoff.html">Bracket ›</a></h3>${BRACKET.title.slice(0,3).map(x=>`<a class="it" href="${tlink(x.team)}">${badge(x.team)}<span class="t">${esc(x.team)}</span><span class="r">${pct1(x.p)}</span></a>`).join('')}</div>`);}
 const close=u.slice().sort((a,b)=>Math.abs(a.model_spread)-Math.abs(b.model_spread)).slice(0,3);
 if(close.length)out.push(`<div class="panel"><h3>Closest games</h3>${close.map(g=>it(g,sprTxt(g,g.model_spread),' ')).join('')}</div>`);
 const dis=u.filter(g=>v2Of(g)).map(g=>({g,d:Math.abs(-v2Of(g).margin-g.model_spread)})).sort((a,b)=>b.d-a.d).slice(0,3);
 if(dis.length)out.push(`<div class="panel"><h3>Models disagree</h3>${dis.map(x=>it(x.g,`${x.d.toFixed(1)} pts`,'<span class="when">apart</span>')).join('')}</div>`);
 const ups=u.filter(g=>(g.market||{}).spread!=null&&Math.sign(g.market.spread)!==0&&Math.sign(g.model_spread)!==0&&Math.sign(g.market.spread)!==Math.sign(g.model_spread))
  .map(g=>{const dog=g.market.spread<0?g.away:g.home,p=dog===g.home?g.p_home_win:1-g.p_home_win;return {g,dog,p};}).sort((a,b)=>b.p-a.p).slice(0,3);
 if(ups.length)out.push(`<div class="panel"><h3>Model picks the underdog</h3>${ups.map(x=>it(x.g,winPct(x.p),esc(shortT(x.dog)))).join('')}</div>`);
 document.getElementById('ins').innerHTML=out.join('');}
// ---- draw ----
let selId=null;
const narrow=()=>matchMedia('(max-width:1060px)').matches;
function draw(){
 const L=document.getElementById('glist');L.className='glist mode-'+mode;
 const rows=ALLG.filter(keep);const up=rows.filter(g=>!g.completed).sort(SORT[sortBy]),done=rows.filter(g=>g.completed).sort((a,b)=>new Date(b.start)-new Date(a.start));
 const head=d=>`<div class="dayh"><span class="d">${esc(d)}</span><span class="h-mu">Matchup</span><span class="rt">Proj.</span><span class="rt">Win %</span><span class="rt h-ms">Model spread</span><span class="h-st"></span></div>`;
 let h='';
 if(sortBy==='time'){let last='';for(const g of up){const d=new Date(g.start).toLocaleDateString('en-US',{timeZone:'America/Chicago',weekday:'short',month:'short',day:'numeric'});if(d!==last){h+=head(d);last=d;}h+=row(g);}}
 else if(up.length){h+=head('Upcoming');h+=up.map(row).join('');}
 if(done.length){h+=`<div class="dayh"><span class="d">Final</span><span class="h-mu"></span><span class="rt">Score</span><span class="rt">Pregame</span><span class="rt h-ms"></span><span class="h-st"></span></div>`+done.map(row).join('');}
 L.innerHTML=h||`<div class="empty">${filt==='watch'?'Nothing on your watchlist yet. Tap the star on any game, or follow a team from its page.':'No games match these filters.'}</div>`;
 L.querySelectorAll('.gm').forEach(el=>{el.onclick=e=>{if(e.target.closest('a,button'))return;select(+el.dataset.id,true);};el.onkeydown=e=>{if((e.key==='Enter'||e.key===' ')&&e.target===el){e.preventDefault();select(+el.dataset.id,true);}};});
 if(selId&&!rows.some(g=>g.game_id===selId))selId=null;
 if(!selId){const pick=up.find(isWatch)||up.find(isFlag)||up[0]||done[0];selId=pick?pick.game_id:null;}
 select(selId,false);}
function select(id,user){
 selId=id;const g=ALLG.find(x=>x.game_id===id);
 document.querySelectorAll('.gm').forEach(el=>{const on=+el.dataset.id===id;el.classList.toggle('sel',on);el.setAttribute('aria-expanded',on&&narrow()?'true':'false');const d=el.querySelector('.gdet');if(d)d.remove();});
 document.getElementById('side').innerHTML=panel(g);
 if(g&&narrow()&&user){const el=document.getElementById('g'+id);if(el){el.insertAdjacentHTML('beforeend',`<div class="gdet">${panel(g)}</div>`);}}
 if(user&&g&&history.replaceState)history.replaceState(null,'','#g'+id);}
document.getElementById('ins').addEventListener('click',e=>{const a=e.target.closest('[data-sel]');if(!a)return;e.preventDefault();filt='all';drawFilters();draw();select(+a.dataset.sel,true);const el=document.getElementById('g'+a.dataset.sel);if(el)el.scrollIntoView({block:'center',behavior:RM?'auto':'smooth'});});
document.addEventListener('watch',()=>{drawFilters();if(filt==='watch')draw();else document.getElementById('side').innerHTML=panel(ALLG.find(x=>x.game_id===selId));});
function fromHash(){const m=location.hash.match(/^#g(\d+)$/);if(m){const id=+m[1];if(ALLG.some(g=>g.game_id===id)){if(!ALLG.filter(keep).some(g=>g.game_id===id)){filt='all';drawFilters();draw();}select(id,true);const el=document.getElementById('g'+id);if(el)el.scrollIntoView({block:'center'});}}
 else if(location.hash==='#saved'){filt='watch';drawFilters();draw();}}
window.addEventListener('hashchange',fromHash);
insights();drawFilters();draw();fromHash();
"""

TEAM_BODY = NAV("team", "") + r"""<div id="tp"></div>"""
TEAM_JS = r"""
const MD=window.MODEL||{};
const V2G=Object.fromEntries(((window.V2||{}).games||[]).map(v=>[v.game_id,v]));
const TI=Object.fromEntries((D.teams||[]).map((t,i)=>[t.team,{...t,rank:i+1}]));
const NT=(D.teams||[]).length;
const s1=x=>x==null?'—':(Math.abs(x)<0.05?'0.0':(x>0?'+':'−')+Math.abs(x).toFixed(1));
const ord=n=>`#${n}`;
const lc=s=>s.replace(/^\w/,c=>c.toLowerCase());
function findTeam(x){x=(x||'').trim();if(!x)return null;if(TI[x])return x;const l=x.toLowerCase();
 const all=Object.keys(TI);let m=all.filter(t=>t.toLowerCase()===l);if(!m.length)m=all.filter(t=>t.toLowerCase().startsWith(l));if(!m.length)m=all.filter(t=>t.toLowerCase().includes(l));return m.length?m[0]:null;}
function schedOf(t){return (D.schedule||[]).filter(r=>r[2]===t||r[3]===t).map(r=>({wk:r[0],start:r[1],home:r[2],away:r[3],neutral:r[4],hp:r[5],ap:r[6],done:r[7]}));}
function slateGame(r){return (D.games||[]).find(g=>g.home===r.home&&g.away===r.away&&Math.abs(new Date(g.start)-new Date(r.start))<4*864e5);}
function winFor(t,r){const g=slateGame(r);if(g&&g.p_home_win!=null)return {p:g.home===t?g.p_home_win:1-g.p_home_win,src:'week',g};
 if(!MD.conv||!known(r.home)||!known(r.away))return null;const pr=project(r.home,r.away,r.neutral);const p=winP(pr.ph-pr.pa);return {p:r.home===t?p:1-p,src:'formula',m:r.home===t?pr.ph-pr.pa:pr.pa-pr.ph};}
function ratingChart(t){
 const h=((D.rating_hist||{})[t]||[]).filter(x=>x[1]!=null);if(h.length<2)return '<div class="when">Not enough weekly ratings yet.</div>';
 const Wd=Math.max(320,Math.min(640,(document.getElementById('tp').clientWidth||640)-40)),H=Wd<480?180:200,lo=Math.min(...h.map(x=>x[1]))-1,hi=Math.max(...h.map(x=>x[1]))+1;
 const X=i=>44+(Wd-60)*i/(h.length-1),Y=v=>12+(H-40)*(hi-v)/(hi-lo||1);
 const lab=w=>w===0?'Pre':w>20?'Bowls':'W'+w;
 const step=Math.max(1,Math.ceil(h.length/(Wd<480?5:7)));
 const gl=[];const span=hi-lo,inc=span>12?4:span>6?2:1;for(let v=Math.ceil(lo/inc)*inc;v<=hi;v+=inc)gl.push(v);
 const c=tcol(t);
 const path=h.map((x,i)=>`${i?'L':'M'}${X(i).toFixed(1)},${Y(x[1]).toFixed(1)}`).join('');
 const area=path+`L${X(h.length-1).toFixed(1)},${H-28}L${X(0).toFixed(1)},${H-28}Z`;
 return `<svg viewBox="0 0 ${Wd} ${H}" role="img" aria-label="${esc(t)} power rating by week, from ${s1(h[0][1])} to ${s1(h[h.length-1][1])}">
 <defs><linearGradient id="rg" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="${c}" stop-opacity=".22"/><stop offset="1" stop-color="${c}" stop-opacity="0"/></linearGradient></defs>
 ${gl.map(v=>`<line x1="44" x2="${Wd-12}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--line)"/><text x="38" y="${Y(v)+4}" text-anchor="end" font-size="11" fill="var(--faint)">${v>0?'+':v<0?'−':''}${Math.abs(v)}</text>`).join('')}
 <path d="${area}" fill="url(#rg)"/><path d="${path}" fill="none" stroke="${c}" stroke-width="2.5" stroke-linejoin="round"/>
 ${h.map((x,i)=>`<circle cx="${X(i)}" cy="${Y(x[1])}" r="${i===h.length-1?4.5:2.5}" fill="${i===h.length-1?c:'var(--card)'}" stroke="${c}" stroke-width="1.5"><title>${lab(x[0])}: ${s1(x[1])}</title></circle>`).join('')}
 ${h.map((x,i)=>i%step===0||i===h.length-1?`<text x="${X(i)}" y="${H-8}" text-anchor="middle" font-size="11" fill="var(--faint)">${lab(x[0])}</text>`:'').join('')}
 <text x="${X(0)+6}" y="${Y(h[0][1])-8}" font-size="12" font-weight="600" fill="var(--muted)">${s1(h[0][1])}</text>
 <text x="${X(h.length-1)-6}" y="${Y(h[h.length-1][1])-10}" text-anchor="end" font-size="13" font-weight="700" fill="var(--text)">${s1(h[h.length-1][1])}</text></svg>`;}
function trendTxt(t){const h=((D.rating_hist||{})[t]||[]).filter(x=>x[1]!=null);if(h.length<3)return '';
 const cur=h[h.length-1][1],ins=h.slice(1);const lo=ins.reduce((a,b)=>b[1]<a[1]?b:a),hi=ins.reduce((a,b)=>b[1]>a[1]?b:a);
 const wk=w=>w>20?'the bowls':`Week ${w}`;
 if(lo[0]!==h[h.length-1][0]&&cur-lo[1]>=1)return `${esc(t)} has climbed ${(cur-lo[1]).toFixed(1)} points since its ${wk(lo[0])} low.`;
 if(hi[0]!==h[h.length-1][0]&&hi[1]-cur>=1)return `${esc(t)} has slipped ${(hi[1]-cur).toFixed(1)} points from its ${wk(hi[0])} high.`;
 const d=cur-h[0][1];return Math.abs(d)<1?`${esc(t)} is rated about where it started the season.`:`${esc(t)} is ${Math.abs(d).toFixed(1)} points ${d>0?'better':'worse'} than its preseason rating.`;}
// What changed: the latest rating move, next to the games played since and how they compared with the forecast
function whatChanged(t){
 const h=((D.rating_hist||{})[t]||[]).filter(x=>x[1]!=null);if(h.length<2)return '';
 const [w0,r0]=h[h.length-2],[w1,r1]=h[h.length-1],d=r1-r0;
 const wl=w=>w===0?'the preseason':w>20?'the bowls':'Week '+w;
 const gs=(D.schedule||[]).filter(r=>(r[2]===t||r[3]===t)&&r[7]&&r[5]!=null&&r[0]>w0&&r[0]<=w1);
 const mv=Math.abs(d)<0.05?`Unchanged since ${wl(w0)}.`:`${d>0?'Up':'Down'} ${Math.abs(d).toFixed(1)} since ${wl(w0)}.`;
 const gtx=gs.map(r=>{const home=r[2]===t,opp=home?r[3]:r[2],us=home?r[5]:r[6],them=home?r[6]:r[5];
  const res=`${us>them?'Beat':'Lost to'} ${esc(opp)} ${Math.max(us,them)}–${Math.min(us,them)}`;
  if(r[8]==null)return res+'.';
  const exp=home?-r[8]:r[8],diff=(us-them)-exp;
  const e=Math.abs(exp)<0.5?'a toss-up':`a ${Math.round(Math.abs(exp))}-point ${exp>0?'win':'loss'}`;
  return `${res}; the model expected ${e}, so ${Math.abs(diff)<1?'about as expected':`${Math.round(Math.abs(diff))} points ${diff>0?'better':'worse'} than expected`}.`;}).join(' ');
 const note=!gs.length&&Math.abs(d)<0.05?'':`<span class="when">Ratings also move with other teams' results, which re-rate past opponents${gs.length?'':'; that is all of this change'}.</span>`;
 return `<p class="wc"><b>What changed:</b> ${mv} ${gtx||'No game since then.'} ${note}</p>`;}
function picker(msg){
 const by={};for(const t of D.teams||[]){(by[t.conf||'Other']=by[t.conf||'Other']||[]).push(t);}
 document.querySelector('.phead').hidden=false;document.getElementById('povl').textContent=`${D.season} season`;document.getElementById('ptitle').textContent='Teams';
 document.getElementById('sub').textContent=msg||'Pick a team for its page: ratings, schedule, chances and trends.';
 document.getElementById('tp').innerHTML=`<div class="chartgrid">${Object.keys(by).sort().map(c=>`<div class="chart"><h4>${esc(c)}</h4>${by[c].map(t=>`<a class="it" style="display:flex;align-items:center;gap:8px;padding:5px 0;text-decoration:none" href="${tlink(t.team)}">${badge(t.team)}<span>${esc(t.team)}</span><span class="when" style="margin-left:auto">#${TI[t.team].rank}</span></a>`).join('')}</div>`).join('')}</div>`;}
function render(){
 const raw=decodeURIComponent(location.hash.slice(1));const t=findTeam(raw);
 if(!t){picker(raw?`No FBS team matches “${raw}”. Pick one:`:null);return;}
 if(t!==raw&&history.replaceState)history.replaceState(null,'',tlink(t));
 const T=TI[t],c=tcol(t),c2=tcol2(t);document.title=`${t} · CFB Model`;document.querySelector('.phead').hidden=true;
 document.getElementById('povl').textContent='';document.getElementById('ptitle').textContent='';document.getElementById('sub').textContent='';
 const S=schedOf(t);let w=0,l=0;for(const r of S){if(!r.done||r.hp==null)continue;const won=r.home===t?r.hp>r.ap:r.ap>r.hp;won?w++:l++;}
 const rem=S.filter(r=>!r.done);const rp=rem.map(r=>({r,x:winFor(t,r)}));
 const expW=w+rp.reduce((a,b)=>a+(b.x?b.x.p:0),0);
 const pm=ratingPM(t),mv=T.prev_rank?T.prev_rank-T.rank:0;
 const rk=(v,n)=>`<small>${ord(v)}</small>`;
 const confT=(D.teams||[]).filter(x=>x.conf&&x.conf===T.conf);const cr=confT.findIndex(x=>x.team===t)+1;
 // next game
 const nx=rem[0];let ng='';
 if(nx){const opp=nx.home===t?nx.away:nx.home,g=slateGame(nx),v=g?V2G[g.game_id]:null,x=winFor(t,nx);
  const spT=s=>s==null?'—':(s===0?'PK':`${esc(t)} ${s<0?'−':'+'}${Math.abs(s).toFixed(1)}`);
  const cur=g?(g.home===t?g.model_spread:-g.model_spread):(x&&x.m!=null?-x.m:null);
  const v2s=v?(g.home===t?v.spread:-v.spread):null,v2p=v?(g.home===t?v.p_home:1-v.p_home):null;
  const where=nx.neutral?'Neutral site':nx.home===t?'Home':'Away';
  ng=`<div class="panel ng"><div class="ovl">Next game / ${esc(ctDay(nx.start))} · ${esc(ctShort(nx.start))} CT</div>
  <h2 style="margin:6px 0 2px">${esc(t)} ${nx.neutral?'vs':nx.home===t?'vs':'at'} <a href="${tlink(opp)}">${esc(opp)}</a></h2><div class="when">${where}${g&&g.bowl?' · '+esc(g.bowl):''}</div>
  <div class="vsr"><span class="cap">Model</span><span class="cap">Spread</span><span class="cap">${esc(t)} win</span>
  <span>Current</span><b>${spT(cur)}</b><b>${x?winPct(x.p):'—'}</b>
  ${v?`<span>Model 2.0 <span class="when">research</span></span><b>${spT(v2s)}</b><b>${winPct(v2p)}</b>`:''}</div>
  ${v&&x?`<p class="when" style="margin:6px 0 0">${Math.abs(v2p-x.p)>=0.05?`The two forecasts differ by ${Math.round(Math.abs(v2p-x.p)*100)} percentage points.`:'The two forecasts agree closely.'}</p>`:''}
  <div class="lks">${g?`<a class="lk" href="index.html#g${g.game_id}">Game on the board ${ICON.chev}</a>`:''}<a class="lk" href="matchup.html#${encodeURIComponent(t)}|${encodeURIComponent(opp)}|${nx.neutral?0:nx.home===t?1:2}">Matchup ${ICON.chev}</a></div></div>`;}
 // playoff
 let po='';const B=window.BRACKET;if(B){const r=B.rows.find(x=>x.team===t);if(r){po=`<div class="panel"><div class="ovl">College Football Playoff · ${r.seed} seed</div>
  ${[['Reach the semifinals',r.qf],['Reach the final',r.semi],['Win the title',r.title]].map(([l,p])=>`<div class="kv"><span>${l}</span><span><b class="num" style="font-size:17px">${p>=0.9995?'✓':p<0.0005?'Out':winPct(p)}</b>${p>0&&p<1?`<span class="prob"><span style="width:${(p*100).toFixed(1)}%"></span></span>`:''}</span></div>`).join('')}
  <div class="lks"><a class="lk" href="playoff.html">Full bracket ${ICON.chev}</a></div></div>`;}}
 // strengths
 const cats=[['Power rating',T.rank],['Points scored vs average',T.off_pts_rank],['Points allowed vs average',T.def_pts_rank],['Offensive EPA per play',T.off_rank],['Defensive EPA per play',T.def_rank]].filter(x=>x[1]);
 const best=cats.slice().sort((a,b)=>a[1]-b[1])[0],worst=cats.slice().sort((a,b)=>b[1]-a[1])[0];
 const schedRows=S.map(r=>{const opp=r.home===t?r.away:r.home,at=r.neutral?'vs':r.home===t?'vs':'at';
  let res;if(r.done&&r.hp!=null){const us=r.home===t?r.hp:r.ap,them=r.home===t?r.ap:r.hp;res=`<span class="res ${us>them?'W':'L'}">${us>them?'W':'L'}</span> <span class="num" style="font-size:16px">${us}–${them}</span>`;}
  else{const x=winFor(t,r);res=x?`<span class="num" style="font-size:16px;font-weight:600">${winPct(x.p)}</span><span class="prob"><span style="width:${(x.p*100).toFixed(1)}%"></span></span>`:'<span class="muted">—</span>';}
  return `<tr><td class="when" style="white-space:nowrap">${r.wk>20?'Bowl':'Wk '+r.wk}</td><td>${at} ${badge(opp)} <a href="${tlink(opp)}">${esc(opp)}</a>${TRANK[opp]?` <span class="when">#${TRANK[opp]}</span>`:''}</td><td style="text-align:right;white-space:nowrap">${res}</td></tr>`;}).join('');
 document.getElementById('tp').innerHTML=`
 <section class="thero" style="--c:${c};--c2:${c2}">
  <div class="row1">${badge(t,'lg')}<div><div class="ovl">Teams / ${esc(T.conf||'FBS')} / ${D.season} season</div><h1>${esc(t)} <span class="num" style="font-size:28px;color:var(--muted);font-weight:600;margin-left:6px">${w}–${l}</span></h1></div>
  <div class="acts">${starBtn('t',t,'Follow '+t)}<a class="btn" href="matchup.html#${encodeURIComponent(t)}|${encodeURIComponent(nx?(nx.home===t?nx.away:nx.home):'')}|0">Compare teams ${ICON.chev}</a></div></div>
  <div class="tiles">
   <div><div class="cap">FBS rank</div><div class="v">#${T.rank}<small>of ${NT}${mv?` · ${mv>0?'▲':'▼'}${Math.abs(mv)}`:''}</small></div></div>
   <div><div class="cap">Power rating</div><div class="v">${s1(T.power)}${pm?`<small>±${pm.toFixed(1)}</small>`:''}</div></div>
   <div><div class="cap">Offense</div><div class="v">${s1(T.off_pts)}${T.off_pts_rank?rk(T.off_pts_rank):''}</div></div>
   <div><div class="cap">Defense</div><div class="v">${s1(T.def_pts)}${T.def_pts_rank?rk(T.def_pts_rank):''}</div></div>
   <div><div class="cap">Pace</div><div class="v">${fmt(T.pace)}<small>plays / game</small></div></div>
  </div></section>
 <div class="tgrid">
  <div>
   <div class="panel rchart"><h2>Power rating through the season</h2><div class="when">Points better than an average FBS team on a neutral field</div>${ratingChart(t)}<p style="margin:6px 0 0;font-size:14.5px">${trendTxt(t)}</p>${whatChanged(t)}</div>
   <div class="panel" style="margin-top:18px"><h2>Schedule and results</h2><div class="when">${rem.length?`Win chances for games still to play · projected record <b>${expW.toFixed(1)}–${(w+l+rem.length-expW).toFixed(1)}</b>`:'Season complete'}</div>
    <table class="sched" style="margin-top:8px"><tbody>${schedRows}</tbody></table></div>
  </div>
  <div style="display:flex;flex-direction:column;gap:18px">
   ${ng}${po}
   <div class="panel"><h2>Strengths</h2><div class="when">Rank among ${NT} FBS teams</div>
    ${cats.map(([n,r])=>`<div class="kv"><span>${n}</span><span class="${r<=NT*0.2?'up':r>NT*0.6?'down':''}" style="font-weight:600">#${r}</span></div>`).join('')}
    <p class="when" style="margin:8px 0 0">Best: ${esc(lc(best[0]))} (#${best[1]}). Weakest: ${esc(lc(worst[0]))} (#${worst[1]}). Offense and defense are points per game against an average FBS opponent.</p></div>
   ${confT.length>1?`<div class="panel"><h2>${esc(T.conf)}</h2><div class="when">${esc(t)} is #${cr} of ${confT.length} by power rating</div>
    ${confT.map((x,i)=>`<div class="kv"${x.team===t?' style="font-weight:700"':''}><span>${i+1}. ${badge(x.team)} <a href="${tlink(x.team)}">${esc(x.team)}</a></span><span class="num" style="font-size:16px">${s1(x.power)}</span></div>`).join('')}</div>`:''}
  </div></div>`;
 window.scrollTo(0,0);}
window.addEventListener('hashchange',render);render();
"""

MATCHUP_BODY = NAV("m", "Matchup") + r"""
<div class="mtop">
 <div class="pick"><span id="b1"></span><input list="tlist" id="t1" placeholder="Team 1" autocomplete="off" aria-label="Team 1"></div>
 <button class="btn" id="swap" type="button" title="Swap teams" aria-label="Swap teams">⇄</button>
 <div class="pick"><span id="b2"></span><input list="tlist" id="t2" placeholder="Team 2" autocomplete="off" aria-label="Team 2"></div>
 <div class="seg" id="venue" role="group" aria-label="Venue"><button type="button" data-v="1">At Team 1</button><button type="button" data-v="0" class="on">Neutral</button><button type="button" data-v="2">At Team 2</button></div>
 <span class="sp"></span>
 <button class="btn" id="edit" type="button" aria-expanded="false" aria-controls="assume">Edit assumptions</button>
 <button class="btn pri" id="share" type="button">Share ›</button>
 <datalist id="tlist"></datalist>
</div>
<div class="panel assume" id="assume" hidden style="padding:14px 16px;margin-bottom:16px">
 <div class="scen" style="margin:0"><label for="adj"><b>What-if:</b> Team 1 is</label><input type="range" id="adj" min="-14" max="14" step="0.5" value="0" aria-describedby="adjv"><span id="adjv" class="nw">0 pts</span><span class="when" style="display:inline">stronger (negative = weaker)</span><button class="chip" id="adjr" type="button" hidden>Reset</button></div>
 <div class="presets" style="margin-top:10px"><button class="chip" type="button" data-adj="-7" data-who="1">Team 1 backup QB</button><button class="chip" type="button" data-adj="-7" data-who="2">Team 2 backup QB</button><button class="chip" type="button" data-adj="-3" data-who="1">Team 1 key starter out</button><button class="chip" type="button" data-adj="-3" data-who="2">Team 2 key starter out</button></div>
 <p class="when" style="margin:10px 0 0">A scenario, not a projection: it moves the margin and leaves the total alone. The presets are rough typical values (a backup QB about 7 points, another key starter about 3), not measured for these teams. The link remembers it.</p>
</div>
<div id="mout"></div>
<details class="help" style="margin-top:18px"><summary>How to read this page</summary><ul>
<li>The projection uses the same ratings and formula as the weekly projections, as of the latest update. It doesn't include manual adjustments or QB news, and it isn't a betting pick.</li>
<li>Win chances and the 80% range come from how far off past projections have been, so even a 10-point favorite loses about a quarter of the time.</li>
<li>Fair odds are the moneyline that matches the win chance with no sportsbook margin.</li>
<li>Share a matchup with the button or the address bar: the link keeps the teams, the venue and any what-if.</li></ul></details>
"""
MATCHUP_JS = r"""
const MD=window.MODEL||{};
const TEAMS=(D.teams||[]).map(t=>t.team);const FCS=Object.keys(MD.tiers||{}).filter(t=>MD.tiers[t]==='FCS').sort();
const ALL=[...TEAMS.slice().sort(),...FCS];
const TI=Object.fromEntries((D.teams||[]).map((t,i)=>[t.team,{...t,rank:i+1}]));const NT=TEAMS.length;
document.getElementById('povl').textContent=`${D.season} season · ${ratedThrough()}`;
document.getElementById('ptitle').textContent='Matchup';
document.getElementById('sub').textContent='Any two teams, any venue: the same ratings and formula as the weekly projections.';
document.getElementById('tlist').innerHTML=ALL.map(t=>`<option value="${esc(t)}">`).join('');
const cands=x=>{const l=(x||'').trim().toLowerCase();if(!l)return [];
 let m=ALL.filter(t=>t.toLowerCase()===l);if(m.length)return m;
 m=ALL.filter(t=>t.toLowerCase().startsWith(l));if(!m.length)m=ALL.filter(t=>t.toLowerCase().includes(l));
 if(m.length>1){const sh=m.reduce((a,b)=>a.length<=b.length?a:b);if(m.every(t=>t.startsWith(sh)))return [sh];}
 return m;};
function resolve(x){x=(x||'').trim();if(!x)return '';if(known(x))return x;const m=cands(x);return m.length===1?m[0]:null;}
const s1=x=>x==null?'—':(Math.abs(x)<0.05?'0.0':(x>0?'+':'−')+Math.abs(x).toFixed(1));
const i1=document.getElementById('t1'),i2=document.getElementById('t2'),vb=document.getElementById('venue');
const adjEl=document.getElementById('adj'),adjR=document.getElementById('adjr'),asm=document.getElementById('assume'),edit=document.getElementById('edit');
let venue=0,adj=0;
const setAdj=v=>{adj=Math.max(-14,Math.min(14,Math.round((+v||0)*2)/2));adjEl.value=adj;document.getElementById('adjv').textContent=`${adj>0?'+':adj<0?'−':''}${Math.abs(adj)} pts`;adjR.hidden=!adj;};
const setVenue=v=>{venue=v;vb.querySelectorAll('[data-v]').forEach(x=>{const on=+x.dataset.v===venue;x.classList.toggle('on',on);x.setAttribute('aria-pressed',on);});};
const vlabels=()=>{const a=resolve(i1.value)||'Team 1',b=resolve(i2.value)||'Team 2';vb.querySelector('[data-v="1"]').textContent=`At ${a}`;vb.querySelector('[data-v="2"]').textContent=`At ${b}`;
 document.getElementById('b1').innerHTML=resolve(i1.value)?badge(resolve(i1.value)):'';document.getElementById('b2').innerHTML=resolve(i2.value)?badge(resolve(i2.value)):'';};
adjEl.oninput=()=>{setAdj(adjEl.value);go();};adjR.onclick=()=>{setAdj(0);go();};
document.querySelectorAll('[data-adj]').forEach(b=>b.onclick=()=>{setAdj(+b.dataset.adj*(b.dataset.who==='2'?-1:1));if(asm.hidden)toggleEdit(true);go();});
const toggleEdit=v=>{asm.hidden=!v;edit.setAttribute('aria-expanded',String(v));};
edit.onclick=()=>toggleEdit(asm.hidden);
vb.querySelectorAll('[data-v]').forEach(b=>b.onclick=()=>{setVenue(+b.dataset.v);go();});
// Editing a team clears the what-if (it belonged to the old team)
[i1,i2].forEach(el=>{el.oninput=()=>{if(adj)setAdj(0);go();};el.onchange=()=>{const r=resolve(el.value);if(r)el.value=r;go();};});
// Swapping keeps the same scenario: the venue and the what-if follow the teams
document.getElementById('swap').onclick=()=>{[i1.value,i2.value]=[i2.value,i1.value];if(venue)setVenue(3-venue);setAdj(-adj);go();};
document.getElementById('share').onclick=async e=>{const b=e.currentTarget;try{await navigator.clipboard.writeText(location.href);b.textContent='Link copied';}catch(x){b.textContent='Copy the address bar';}setTimeout(()=>{b.textContent='Share ›';},1800);};
// a = Team 1, b = Team 2; venue 1 = a at home, 2 = b at home, 0 = neutral. Returns a's margin, the total and both scores.
function proj(a,b,v,x){let m,t;
 if(v===2){const p=project(b,a,false);m=p.pa-p.ph;t=p.ph+p.pa;}else{const p=project(a,b,v!==1);m=p.ph-p.pa;t=p.ph+p.pa;}
 m+=x||0;return {m,t,sa:(t+m)/2,sb:(t-m)/2,p:winP(m)};}
const recOf=t=>{let w=0,l=0;for(const r of D.schedule||[]){if(!r[7]||r[5]==null)continue;if(r[2]===t){r[5]>r[6]?w++:l++;}else if(r[3]===t){r[6]>r[5]?w++:l++;}}return w+l?`${w}–${l}`:'';};
const meta=t=>{const x=TI[t];return x?[`No. ${x.rank}`,recOf(t),x.conf].filter(Boolean).join(' / '):(MD.tiers&&MD.tiers[t]==='FCS'?'FCS':'');};
const by=(t,m)=>Math.abs(m)<0.05?'Even':`${esc(m>0?t[0]:t[1])} by ${Math.abs(m).toFixed(1)}`;
function scheduled(a,b){return (D.games||[]).find(g=>!g.completed&&((g.home===a&&g.away===b)||(g.home===b&&g.away===a)));}
function emptyState(msg){
 const wk=(D.games||[]).filter(g=>!g.completed&&TI[g.home]&&TI[g.away]).sort((x,y)=>Math.max(TI[x.home].rank,TI[x.away].rank)-Math.max(TI[y.home].rank,TI[y.away].rank)).slice(0,6);
 const top=TEAMS.slice(0,8);
 document.getElementById('mout').innerHTML=`<div class="panel" style="padding:18px 20px">${msg?`<p style="margin-top:0"><b>${msg}</b></p>`:''}
 ${wk.length?`<div class="cap" style="margin-bottom:8px">This week's best games</div><div class="presets">${wk.map(g=>`<a class="chip" href="#${encodeURIComponent(g.away)}|${encodeURIComponent(g.home)}|${g.neutral?0:2}">${esc(g.away)} vs ${esc(g.home)}</a>`).join('')}</div>`:''}
 <div class="cap" style="margin:14px 0 8px">Top teams on a neutral field</div><div class="presets">${top.slice(0,4).map((t,i)=>`<a class="chip" href="#${encodeURIComponent(t)}|${encodeURIComponent(top[7-i])}|0">${esc(t)} vs ${esc(top[7-i])}</a>`).join('')}</div></div>`;}
function hbar(label,va,vb,ra,rb,lowerBetter,fmtv){
 // bar length = how good each team is among FBS teams on this measure (1st = full)
 const sh=r=>r?Math.max(0.04,1-(r-1)/Math.max(1,NT-1)):0.04;const a=sh(ra),b=sh(rb);
 const better=ra&&rb?(ra<rb?'a':rb<ra?'b':''):'';
 return `<div class="h2h"><div class="b l" style="--c:${tcol(A)}"><span style="width:${(a*100).toFixed(0)}%"></span></div><div class="lab">${label}</div><div class="b r" style="--c:${tcol(Bt)}"><span style="width:${(b*100).toFixed(0)}%"></span></div>
 <div class="vals"><span>${better==='a'?'<b>':''}${fmtv(va)}${ra?` · #${ra}`:''}${better==='a'?'</b>':''}</span><span>${better==='b'?'<b>':''}${fmtv(vb)}${rb?` · #${rb}`:''}${better==='b'?'</b>':''}</span></div></div>`;}
let A='',Bt='';
function go(){
 vlabels();
 const ra=i1.value.trim(),rb=i2.value.trim();const a=resolve(ra),b=resolve(rb);
 if(!a||!b){const bad=[[ra,a],[rb,b]].filter(([x,r])=>x&&r===null).map(([x])=>x);
  const sug=bad.length?cands(bad[0]).slice(0,6):[];
  emptyState(bad.length?(sug.length?`“${esc(bad[0])}” could be: `+sug.map(s=>esc(s)).join(', '):`No team matches “${esc(bad[0])}”.`):null);
  if(history.replaceState)history.replaceState(null,'',location.pathname+(a||b?`#${encodeURIComponent(a||'')}|${encodeURIComponent(b||'')}|${venue}`:''));return;}
 if(a===b){emptyState('Pick two different teams.');return;}
 A=a;Bt=b;
 if(history.replaceState)history.replaceState(null,'',`#${encodeURIComponent(a)}|${encodeURIComponent(b)}|${venue}${adj?'|'+adj:''}`);
 const r=proj(a,b,venue,adj),r0=adj?proj(a,b,venue,0):null;
 const fav=r.m>=0?a:b,dog=fav===a?b:a,ta=TI[a]||{},tb=TI[b]||{};
 const neg=r.sa<0||r.sb<0;
 const vtxt=venue===0?'Neutral site':`At ${venue===1?a:b}`;
 const sg=scheduled(a,b);
 const msd=MD.margin_sd||16,lo=r.m-1.2816*msd,hi=r.m+1.2816*msd;
 const rng=x=>Math.abs(x)<0.5?'a tie':x>0?`${esc(a)} by ${Math.round(x)}`:`${esc(b)} by ${Math.round(-x)}`;
 const vv=[1,0,2].map(v=>({v,r:proj(a,b,v,adj)}));const swing=Math.abs(vv[0].r.m-vv[2].r.m);
 // where the favorite stands out: its best rank among the measures
 const cats=t=>{const x=TI[t]||{};return [['points prevented against an average opponent',x.def_pts_rank],['points scored against an average opponent',x.off_pts_rank],['offensive efficiency (EPA per play)',x.off_rank],['defensive efficiency (EPA per play allowed)',x.def_rank]].filter(c=>c[1]);};
 const bestOf=t=>cats(t).sort((p,q)=>p[1]-q[1])[0];
 const bf=bestOf(fav),bd=bestOf(dog);
 const stand=`${bf?`<p class="stand"><b>${esc(fav)}</b> ranks No. ${bf[1]} in ${bf[0]}.</p>`:''}${bd?`<p class="stand" style="margin-top:6px"><b>${esc(dog)}</b>'s best: No. ${bd[1]} in ${bd[0]}.</p>`:''}`;
 const row=(l,x,y,rx,ry,f,lowerBetter)=>{const ba=rx&&ry&&rx<ry,bb=rx&&ry&&ry<rx;return `<tr><td>${l}</td><td class="${ba?'best':''}">${f(x)}${rx?`<small>#${rx}</small>`:''}</td><td class="${bb?'best':''}">${f(y)}${ry?`<small>#${ry}</small>`:''}</td></tr>`;};
 const pmA=ratingPM(a),pmB=ratingPM(b);
 document.getElementById('mout').innerHTML=`
 <section class="mhero"><div class="bands"><span style="--c:${tcol(a)}"></span><span style="--c:${tcol(b)}"></span></div><div class="in">
  <div class="mrow">
   <div class="tm">${badge(a,'lg')}<div><div class="nm"><a href="${tlink(a)}">${esc(a)}</a></div><div class="meta">${esc(meta(a))}</div></div></div>
   <div class="mscore2"><div class="cap">${esc(vtxt)} / ${sg?'Scheduled '+esc(ctDay(sg.start)):'Hypothetical'}</div>
    <div class="v">${neg?'—':Math.round(r.sa)}<i>–</i>${neg?'—':Math.round(r.sb)}</div>
    <div class="s">${by([a,b],r.m)} / ${r.t.toFixed(1)} total points</div></div>
   <div class="tm r"><div><div class="nm"><a href="${tlink(b)}">${esc(b)}</a></div><div class="meta">${esc(meta(b))}</div></div>${badge(b,'lg')}</div>
  </div>
  <div class="wpb"><div class="lab"><span><b>${winPct(r.p)}</b>${esc(a)}</span><span class="cap">Win probability</span><span>${esc(b)}<b style="margin:0 0 0 6px">${winPct(1-r.p)}</b></span></div>
   <div class="wbar2"><span style="width:${(r.p*100).toFixed(1)}%;background:${tcol(a)}"></span><span style="width:${((1-r.p)*100).toFixed(1)}%;background:${tcol(b)}"></span></div></div>
  ${neg?`<p class="when" style="margin:10px 0 0">A projected score below zero isn't meaningful, so the scores are hidden. The margin and win chance still apply.</p>`:''}
  ${r0?`<p class="when" style="margin:10px 0 0">Includes your what-if: ${esc(a)} ${adj>0?'+':'−'}${Math.abs(adj)} pts. Without it: ${by([a,b],r0.m)}, ${esc(a)} ${winPct(r0.p)}.</p>`:''}
  ${sg?`<p class="when" style="margin:10px 0 0">These teams play ${esc(ctDay(sg.start))}. The weekly projection (it can include manual adjustments): ${esc(sg.model_spread<0?sg.home:sg.away)} by ${Math.abs(sg.model_spread).toFixed(1)}. <a class="lk" href="index.html#g${sg.game_id}">See the game ${ICON.chev}</a></p>`:''}
 </div></section>
 <div class="mgrid">
  <div style="display:flex;flex-direction:column;gap:18px">
   <div class="panel"><h2>Where ${esc(fav)} stands out</h2>${stand}</div>
   <div class="panel"><h2>Team strength</h2>
    <table class="st"><thead><tr><th></th><th>${esc(a)}</th><th>${esc(b)}</th></tr></thead><tbody>
    ${row('Power rating',ta.power,tb.power,ta.rank,tb.rank,x=>s1(x))}
    ${row('Offense vs. average',ta.off_pts,tb.off_pts,ta.off_pts_rank,tb.off_pts_rank,x=>s1(x))}
    ${row('Defense vs. average',ta.def_pts,tb.def_pts,ta.def_pts_rank,tb.def_pts_rank,x=>s1(x))}
    ${row('Plays per game',ta.pace,tb.pace,null,null,x=>fmt(x))}
    ${pmA||pmB?`<tr><td>Rating uncertainty (80%)</td><td>±${pmA?pmA.toFixed(1):'—'}</td><td>±${pmB?pmB.toFixed(1):'—'}</td></tr>`:''}
    </tbody></table>
    <div class="when" style="margin-top:6px">Points per game against an average FBS team on a neutral field. Unit ratings describe each side; they don't add up to the projection.</div></div>
   <div class="panel"><h2>Head to head</h2><div class="when" style="margin-bottom:6px">Bar length = rank among ${NT} FBS teams (longer is better)</div>
    ${hbar('Power rating',ta.power,tb.power,ta.rank,tb.rank,false,s1)}
    ${hbar('Points scored',ta.off_pts,tb.off_pts,ta.off_pts_rank,tb.off_pts_rank,false,s1)}
    ${hbar('Points prevented',ta.def_pts,tb.def_pts,ta.def_pts_rank,tb.def_pts_rank,false,s1)}
    ${hbar('Offense EPA/play',ta.off,tb.off,ta.off_rank,tb.off_rank,false,epa)}
    ${hbar('Defense EPA/play allowed',ta.deff,tb.deff,ta.def_rank,tb.def_rank,true,epa)}</div>
  </div>
  <div style="display:flex;flex-direction:column;gap:18px">
   <div class="panel venues"><h2>Move the game</h2><div class="when" style="margin-bottom:4px">${esc(a)} win probability by venue</div>
    ${vv.map(x=>`<div class="vr${x.v===venue?' on':''}"><span>${x.v===0?'Neutral site':'At '+esc(x.v===1?a:b)}</span><b>${winPct(x.r.p)}</b><span class="when">${by([a,b],x.r.m)}</span><div class="bar"><span style="width:${(x.r.p*100).toFixed(1)}%;background:${tcol(a)}"></span></div></div>`).join('')}
    <p class="when" style="margin:8px 0 0">Home to away changes the margin by ${swing.toFixed(1)} points.</p></div>
   <div class="panel"><h2>The numbers</h2>
    <div class="kv"><span>Projected margin</span><span>${by([a,b],r.m)}</span></div>
    <div class="kv"><span>80% range</span><span>${rng(lo)} to ${rng(hi)}</span></div>
    <div class="kv"><span>Total points</span><span>${r.t.toFixed(1)}</span></div>
    <div class="kv"><span>Fair moneyline</span><span>${esc(a)} ${fairOdds(r.p)} · ${esc(b)} ${fairOdds(1-r.p)}</span></div>
    <p class="when" style="margin:8px 0 0">Fair odds carry no sportsbook margin. Win chances come from a normal curve sized by past misses (about ${Math.round(msd)} points), so a 10-point favorite still loses about a quarter of the time.</p></div>
  </div></div>`;}
// Link format: #Team1|Team2|venue|what-if (the what-if is optional; older three-part links still work)
(function init(){const h=decodeURIComponent(location.hash.slice(1)).split('|');
 if(h.length>=2){i1.value=h[0]||'';i2.value=h[1]||'';const v=+h[2];setVenue([0,1,2].includes(v)?v:0);const x=parseFloat(h[3]);setAdj(isFinite(x)&&Math.abs(x)<=14?x:0);if(adj)toggleEdit(true);}
 else{setVenue(0);setAdj(0);}
 go();})();
window.addEventListener('hashchange',()=>{const h=decodeURIComponent(location.hash.slice(1)).split('|');if(h.length>=2&&(h[0]!==i1.value||h[1]!==i2.value)){i1.value=h[0];i2.value=h[1];setVenue([0,1,2].includes(+h[2])?+h[2]:0);const x=parseFloat(h[3]);setAdj(isFinite(x)&&Math.abs(x)<=14?x:0);go();}});
"""

PLAYOFF_BODY = NAV("playoff", "Playoff odds") + r"""<div id="po"></div>"""
PLAYOFF_JS = r"""const BK0=window.BRACKET;
document.getElementById('povl').textContent=`${D.season} College Football Playoff`;
document.getElementById('ptitle').textContent='Playoff odds';
document.getElementById('sub').innerHTML=BK0?`Every remaining game played out from the current ratings. Tap a team to pick it and see how the odds change. ${freshTxt()}.`:'';
const out=document.getElementById('po');
if(!BK0){out.innerHTML=`<div class="panel" style="padding:18px"><b>No playoff bracket yet.</b> This page fills in once the 12-team field is set.</div>`;}
else{
 const P=D.playoff||[];const S=BK0.seed;const seedOf=t=>+(Object.keys(S).find(k=>S[k]===t)||0);
 const gameOf=(a,b)=>P.find(g=>(g.home===a&&g.away===b)||(g.home===b&&g.away===a));
 const pp=x=>x>=0.9995?'✓':x<0.0005?'—':x>0.995?'>99%':x<0.005?'<1%':Math.round(x*100)+'%';
 // Your picks: winner of a matchup, kept in the address so a bracket can be shared ("#Georgia>BYU,Texas>Wake Forest")
 let picks={};
 const readHash=()=>{picks={};const h=decodeURIComponent(location.hash.slice(1));
  for(const x of h.split(',')){const [w,l]=x.split('>');if(w&&l&&seedOf(w)&&seedOf(l))picks[BK0.pk(w,l)]=w;}};
 const writeHash=()=>{const v=Object.entries(picks).map(([k,w])=>`${w}>${k.split('|').find(t=>t!==w)}`).join(',');
  history.replaceState(null,'',v?'#'+encodeURIComponent(v).replace(/%2C/g,',').replace(/%3E/g,'>'):location.pathname);};
 const odds=()=>{let B=bracketOdds(picks);
  // a pick for a game that can no longer happen (an earlier pick knocked a team out) is dropped
  const stale=Object.keys(picks).filter(k=>!B.occurs.has(k)||k in B.played);
  if(stale.length){stale.forEach(k=>delete picks[k]);B=bracketOdds(picks);writeHash();}
  return B;};
 const delta=(now,was)=>{const d=Math.round((now-was)*100);return Math.abs(d)<1?'':`<span class="dl ${d>0?'up':'down'}">${d>0?'+':'−'}${Math.abs(d)}</span>`;};
 function draw(){
  const BK=odds(),n=Object.keys(picks).length;
  // a matchup box: known teams with their chance to win it (tap to pick); for later rounds the likeliest entrants
  const box=(dist,label,a,b)=>{
   const g=a&&b?gameOf(a,b):null,done=g&&g.completed&&g.hp!=null,k=a&&b?BK.pk(a,b):null,mine=k&&picks[k];
   const t=(team,p,extra)=>{const can=a&&b&&!done;const cls=done?(p>0.5?' win':' out'):mine?(mine===team?' win mine':' out'):'';
    const inner=`<span class="sd">${seedOf(team)||''}</span>${badge(team)}<span class="nm">${esc(team)}</span><span class="p">${extra??pp(p)}</span>`;
    return can?`<button type="button" class="bt pick${cls}" data-w="${esc(team)}" data-l="${esc(team===a?b:a)}" aria-pressed="${mine===team}" title="${mine===team?'Remove this pick':'Pick '+esc(team)+' to win'}">${inner}</button>`
     :`<div class="bt${cls}">${inner}</div>`;};
   let body;
   if(a&&b){body=t(a,dist[a]||0,done?String(g.home===a?g.hp:g.ap):null)+t(b,dist[b]||0,done?String(g.home===b?g.hp:g.ap):null);}
   else body=Object.entries(dist).sort((x,y)=>y[1]-x[1]).slice(0,4).map(([team,p])=>t(team,p)).join('');
   const foot=(g?`${esc((g.bowl||'').replace('College Football Playoff ',''))}${g.start?' · '+esc(ctDay(g.start)):''}`:label)+(mine?' · <b>your pick</b>':'');
   return `<div class="bm">${body}<div class="foot">${foot}</div></div>`;};
  const one=d=>{const e=Object.entries(d).filter(x=>x[1]>0);return e.length===1?e[0][0]:null;};
  const frBox=(hi,lo)=>box(BK.fr[hi],'First round',S[hi],S[lo]);
  const qfBox=(top,fr)=>{const b=one(BK.fr[fr]);return b?box(BK.qf[top],'Quarterfinal',S[top],b):box(BK.qf[top],'Quarterfinal');};
  const sfBox=(x,y,d)=>{const a=one(BK.qf[x]),b=one(BK.qf[y]);return a&&b?box(d,'Semifinal',a,b):box(d,'Semifinal · likeliest teams');};
  const fa=one(BK.sf.a),fb=one(BK.sf.b),champ=one(BK.fin);
  const fBox=fa&&fb?box(BK.fin,'National championship',fa,fb):box(BK.fin,'Title chances');
  const R0=Object.fromEntries(BK0.rows.map(r=>[r.team,r]));
  const top=BK.finals.slice(0,4);
  out.innerHTML=`
  <div class="pbar">${n?`<span><b>${n} pick${n>1?'s':''}</b> · the odds below assume your picks win</span><button class="btn" id="preset" type="button">Reset to model</button><button class="btn pri" id="pshare" type="button">Share bracket ›</button>`
   :`<span>Tap any team in a game still to be played to pick it. Later rounds fill in as you go.</span>`}</div>
  ${champ&&n?`<div class="champ" style="--c:${tcol(champ)}">${badge(champ,'lg')}<div><div class="ovl">Your champion</div><div class="cn">${esc(champ)}</div><div class="when">Before your picks, the model's title chance for ${esc(champ)} was ${pp(BK0.rows.find(r=>r.team===champ).title)}.</div></div></div>`:''}
  <div class="brk" role="region" aria-label="Bracket">
   <div class="rh">First round</div><div class="rh">Quarterfinals</div><div class="rh">Semifinals</div><div class="rh">${fa&&fb?'Final':'Champion'}</div>
   <div class="rd">${frBox(8,9)}${frBox(5,12)}${frBox(7,10)}${frBox(6,11)}</div>
   <div class="rd">${qfBox(1,8)}${qfBox(4,5)}${qfBox(2,7)}${qfBox(3,6)}</div>
   <div class="rd">${sfBox(1,4,BK.sf.a)}${sfBox(2,3,BK.sf.b)}</div>
   <div class="rd">${fBox}</div>
  </div>
  ${top.length>1?`<h2 class="mh">Likeliest title games</h2><div class="finals">${top.map(f=>{const w=f.pa>=0.5?f.a:f.b,pw=f.pa>=0.5?f.pa:1-f.pa;
   return `<div class="panel fg"><div class="tm">${badge(f.a)} ${esc(f.a)} <span class="when">vs</span> ${badge(f.b)} ${esc(f.b)}</div><div class="fp"><b>${pp(f.p)}</b> chance this is the final</div><div class="when">${esc(w)} would be favored, ${pp(pw)}. <a class="lnk" href="matchup.html#${encodeURIComponent(f.a)}|${encodeURIComponent(f.b)}|0">Matchup ›</a></div></div>`;}).join('')}</div>`:''}
  <h2 class="mh">Every team's path${n?' <span class="when">with your picks; change from the model in small type</span>':''}</h2>
  <div class="tbl"><table class="odds"><thead><tr><th>Team</th><th>Seed</th><th>Reach the semifinals</th><th>Reach the final</th><th>Win the title</th></tr></thead><tbody>
  ${BK.rows.map(r=>`<tr${r.title===0&&r.semi===0&&r.qf===0?' class="muted"':''}><td>${badge(r.team)} <a href="${tlink(r.team)}">${esc(r.team)}</a></td><td>${r.seed}</td>
   ${['qf','semi','title'].map(k=>`<td><span class="num" style="font-size:17px;font-weight:600;display:inline-block;min-width:44px">${pp(r[k])}</span>${r[k]>0&&r[k]<1?`<span class="prob"><span style="width:${(r[k]*100).toFixed(1)}%"></span></span>`:''}${n?delta(r[k],R0[r.team][k]):''}</td>`).join('')}</tr>`).join('')}
  </tbody></table></div>
  <details class="help" style="margin-top:16px"><summary>How these odds work</summary><ul>
  <li>Each remaining game uses this week's projection when it's already scheduled (quarterfinals), and the same ratings and formula at a neutral site for later rounds. Chances multiply through the bracket exactly; nothing is simulated.</li>
  <li>The bracket is fixed by seed: the 1 seed's side meets the 4 seed's side in one semifinal, the 2 and 3 seeds' sides in the other. The two halves only meet in the final, so the chance of a title game is the chance of each team winning its half.</li>
  <li>Your picks are for exploring: they're treated as certain and change nothing in the model. They live in the page's address, so you can bookmark or share a bracket.</li>
  <li>These are model chances, not betting odds, and they don't include injuries or opt-outs the model can't see.</li></ul></details>`;
  out.querySelectorAll('.bt.pick').forEach(b=>b.onclick=()=>{const k=BK0.pk(b.dataset.w,b.dataset.l);if(picks[k]===b.dataset.w)delete picks[k];else picks[k]=b.dataset.w;writeHash();draw();});
  const r=document.getElementById('preset');if(r)r.onclick=()=>{picks={};writeHash();draw();};
  const s=document.getElementById('pshare');if(s)s.onclick=async e=>{const b=e.currentTarget;try{await navigator.clipboard.writeText(location.href);b.textContent='Link copied';}catch(x){b.textContent='Copy the address bar';}setTimeout(()=>{b.textContent='Share bracket ›';},1800);};
 }
 readHash();draw();
 window.addEventListener('hashchange',()=>{readHash();draw();});
}
"""
