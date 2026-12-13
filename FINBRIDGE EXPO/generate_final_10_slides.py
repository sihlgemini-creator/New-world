import os

with open(r'e:\FINBRIDGE EXPO\assets_logo.txt', 'r', encoding='utf-8') as f:
    LOGO_B64 = f.read().strip()

with open(r'e:\FINBRIDGE EXPO\assets_bg.txt', 'r', encoding='utf-8') as f:
    BG_B64 = f.read().strip()

html_content = '''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SIHL | From Strategy to Automated Execution</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');
*{margin:0;padding:0;box-sizing:border-box}
html,body{width:100%;height:100%;overflow:hidden;background:#071224;font-family:'Inter',system-ui,-apple-system,sans-serif;color:#fff}
body{user-select:none;-webkit-font-smoothing:antialiased}
.deck{width:100vw;height:100vh;position:relative;overflow:hidden}

/* TOP TICKER */
.ticker{position:absolute;top:0;left:0;right:0;height:36px;z-index:400;background:linear-gradient(90deg,#14073d,#1d055f,#0b1f48,#14073d);overflow:hidden;display:flex;align-items:center;border-bottom:1px solid rgba(115,182,43,.35)}
.ticker-track{display:flex;white-space:nowrap;animation:tick 26s linear infinite}
@keyframes tick{0%{transform:translateX(0)}100%{transform:translateX(-50%)}}
.tk{display:inline-flex;align-items:center;padding:0 28px;color:rgba(255,255,255,.85);font-size:10.5px;font-weight:700;letter-spacing:2px;text-transform:uppercase}
.tk::after{content:'';width:4px;height:4px;border-radius:50%;background:#73b62b;margin-left:24px;opacity:.7}

/* PROGRESS BAR */
.pbar{position:absolute;top:0;left:0;height:3.5px;z-index:500;background:linear-gradient(90deg,#73b62b,#3b82f6);transition:width .4s cubic-bezier(.2,.8,.2,1)}

/* SLIDES COMMON */
.slide{position:absolute;inset:0;opacity:0;visibility:hidden;transform:translateX(50px);transition:opacity .45s ease,transform .55s cubic-bezier(.2,.8,.2,1),visibility .45s;background:radial-gradient(ellipse at 60% 40%,#0e2246 0%,#071224 75%);overflow:hidden;display:flex;align-items:center;justify-content:center}
.slide.active{opacity:1;visibility:visible;transform:none;z-index:10}
.slide::before{content:'';position:absolute;inset:0;background-image:linear-gradient(rgba(255,255,255,.025) 1px,transparent 1px),linear-gradient(90deg,rgba(255,255,255,.025) 1px,transparent 1px);background-size:64px 64px;pointer-events:none}

/* CONTAINER - 75% to 85% VIEWPORT FILL */
.inner{position:relative;z-index:10;width:100%;max-width:1560px;height:100%;padding:46px 4vw 60px;display:flex;flex-direction:column;justify-content:center}

/* TYPOGRAPHY */
.kick{font-size:11.5px;letter-spacing:3.5px;font-weight:800;color:#73b62b;text-transform:uppercase;margin-bottom:8px;display:flex;align-items:center;gap:10px}
.kick::before{content:'';width:24px;height:2px;background:linear-gradient(90deg,#73b62b,#3b82f6)}

.h1{font-size:clamp(32px,4vw,62px);font-weight:900;line-height:1.06;letter-spacing:-2px}
.h1 .grn{color:#73b62b}.h1 .blu{color:#38bdf8}

.h2{font-size:clamp(22px,2.4vw,38px);font-weight:800;line-height:1.15;letter-spacing:-1px;margin-bottom:6px}
.h2 .grn{color:#73b62b}.h2 .blu{color:#38bdf8}.h2 .red{color:#ef4444}

.sline{color:rgba(255,255,255,.75);font-size:clamp(13px,1.15vw,16px);line-height:1.5;max-width:1050px;margin-bottom:14px}

/* ON-SCREEN NAV CONTROLS */
.nav-arrow{position:absolute;top:50%;transform:translateY(-50%);z-index:300;width:44px;height:44px;border-radius:50%;background:rgba(8,18,36,.75);border:1px solid rgba(255,255,255,.2);color:#fff;display:flex;align-items:center;justify-content:center;cursor:pointer;transition:all .25s ease;backdrop-filter:blur(8px)}
.nav-arrow:hover{background:#73b62b;border-color:#73b62b;color:#071224;transform:translateY(-50%) scale(1.1);box-shadow:0 0 20px rgba(115,182,43,.45)}
.nav-arrow.prev{left:1.2vw}
.nav-arrow.next{right:3vw}
.nav-arrow svg{width:20px;height:20px;stroke:currentColor;fill:none;stroke-width:2.5}

/* FOOTER */
.footer{position:absolute;bottom:0;left:0;right:0;height:52px;z-index:50;background:linear-gradient(90deg,#14073d,#1d055f,#0b1f48);display:flex;align-items:center;justify-content:space-between;padding:0 3.5vw;border-top:1px solid rgba(255,255,255,.08)}
.footer::before{content:'';position:absolute;right:0;top:0;width:30%;height:100%;background:linear-gradient(135deg,transparent 25%,rgba(115,182,43,.18) 65%,rgba(115,182,43,.3));clip-path:polygon(25% 0,100% 0,100% 100%,0% 100%)}
.f-brand{display:flex;align-items:center;gap:12px;position:relative;z-index:2}
.f-brand img{height:25px}
.f-brand span{color:#8bc34a;font-size:11.5px;font-weight:700;font-style:italic}
.f-mid{color:#fff;font-size:11px;font-weight:700;letter-spacing:2px;text-transform:uppercase;position:relative;z-index:2}
.f-right{color:rgba(255,255,255,.6);font-size:10px;font-weight:600;position:relative;z-index:2}
.f-right span{margin:0 4px}
.f-right span:not(:last-child)::after{content:'|';margin-left:9px;color:rgba(255,255,255,.25)}

/* NAVIGATION DOTS & COUNTERS */
.ndots{position:absolute;right:1vw;top:50%;transform:translateY(-50%);z-index:200;display:flex;flex-direction:column;gap:7px}
.ndot{width:7.5px;height:7.5px;border-radius:50%;background:rgba(255,255,255,.2);cursor:pointer;border:none;padding:0;transition:all .25s}
.ndot:hover{background:rgba(255,255,255,.5)}
.ndot.on{background:#73b62b;transform:scale(1.4);box-shadow:0 0 0 3px rgba(115,182,43,.3)}
.scounter{position:absolute;bottom:60px;left:3.5vw;z-index:200;font-size:11.5px;font-weight:700;color:rgba(255,255,255,.45);display:flex;align-items:center;gap:6px}
.scounter .cur{color:#fff;font-size:16px;font-weight:800}
.scounter .sep{width:12px;height:1px;background:rgba(255,255,255,.3)}
.shint{position:absolute;bottom:60px;right:3.5vw;z-index:200;color:rgba(255,255,255,.35);font-size:9.5px;font-weight:600;letter-spacing:.8px}

/* EXPANDABLE INTERACTION ENGINE */
.exp-btn{display:inline-flex;align-items:center;gap:5px;font-size:10px;font-weight:800;letter-spacing:.8px;text-transform:uppercase;color:#73b62b;background:rgba(115,182,43,.12);border:1px solid rgba(115,182,43,.3);padding:3px 9px;border-radius:4px;margin-top:8px;cursor:pointer;transition:all .2s ease;width:fit-content}
.exp-btn:hover{background:rgba(115,182,43,.3);border-color:#73b62b;color:#fff}
.exp-detail{max-height:0;overflow:hidden;opacity:0;transition:max-height .35s ease,opacity .3s ease;font-size:11.5px;color:rgba(255,255,255,.85);line-height:1.45}
.expanded .exp-detail{max-height:180px;opacity:1;margin-top:8px}
.expanded .exp-btn{background:rgba(115,182,43,.35);border-color:#73b62b;color:#fff}

/* SLIDE 1: TITLE & HERO */
.s1 .bgimg{position:absolute;inset:0;background:linear-gradient(90deg,rgba(7,18,36,.96) 0%,rgba(7,18,36,.82) 48%,rgba(7,18,36,.5) 100%),url("data:image/jpeg;base64,__BG_B64__");background-size:cover;background-position:center;animation:kenburns 22s ease-in-out infinite alternate}
@keyframes kenburns{0%{transform:scale(1)}100%{transform:scale(1.08)}}
.s1 .cine-logo{height:54px;margin-bottom:20px}
.s1 .cine-kicker{font-size:12px;letter-spacing:4px;font-weight:800;color:#73b62b;text-transform:uppercase;margin-bottom:14px;display:flex;align-items:center;gap:12px}
.s1 .cine-kicker::before{content:'';width:32px;height:2.5px;background:linear-gradient(90deg,#73b62b,#38bdf8)}
.s1 .cine-line1{font-size:clamp(38px,5vw,72px);font-weight:900;line-height:1.02;letter-spacing:-2.5px;color:#fff}
.s1 .cine-line2{font-size:clamp(38px,5vw,72px);font-weight:900;line-height:1.02;letter-spacing:-2.5px;color:#73b62b}
.s1 .cine-line3{font-size:clamp(38px,5vw,72px);font-weight:900;line-height:1.02;letter-spacing:-2.5px;color:#fff}
.s1 .cine-rule{width:320px;height:3px;background:linear-gradient(90deg,#73b62b,#38bdf8,transparent);margin:20px 0}
.s1 .cine-sub{font-size:clamp(14px,1.35vw,19px);font-weight:400;color:rgba(255,255,255,.8);line-height:1.45;max-width:750px}
.s1 .cine-badges{display:flex;flex-wrap:wrap;gap:10px;margin-top:22px}
.s1 .c-badge{padding:7px 15px;border-radius:5px;font-size:10.5px;font-weight:800;letter-spacing:1.8px;text-transform:uppercase;background:rgba(255,255,255,.06);border:1px solid rgba(255,255,255,.16);color:rgba(255,255,255,.85)}
.s1 .candles{position:absolute;right:8vw;top:50%;transform:translateY(-50%);display:flex;gap:14px;align-items:center;opacity:.35;pointer-events:none}
.s1 .cnd{width:18px;border-radius:2px;position:relative}
.s1 .cnd.up{background:#73b62b}.s1 .cnd.dn{background:#ef4444}
.s1 .cnd::before{content:'';position:absolute;left:50%;transform:translateX(-50%);width:2.5px}
.s1 .cnd.up::before{background:#73b62b}
.s1 .cnd.dn::before{background:#ef4444}
.s1 .cnd.u1{height:90px}.s1 .cnd.u1::before{top:-14px;height:14px}
.s1 .cnd.u2{height:125px}.s1 .cnd.u2::before{bottom:-18px;height:18px}
.s1 .cnd.d1{height:75px}.s1 .cnd.d1::before{top:-12px;height:12px}
.s1 .cnd.u3{height:145px}.s1 .cnd.u3::before{top:-16px;height:16px}
.s1 .cnd.u4{height:105px}.s1 .cnd.u4::before{bottom:-12px;height:12px}
.s1 .cnd.d2{height:65px}.s1 .cnd.d2::before{bottom:-14px;height:14px}
.s1 .cnd.u5{height:150px}.s1 .cnd.u5::before{top:-12px;height:12px}

/* SLIDE 2: THE HUMAN LAYER */
.s2 .top-box{background:rgba(30,58,110,.25);border-left:4px solid #38bdf8;padding:12px 20px;border-radius:0 10px 10px 0;margin-bottom:16px;font-size:clamp(12.5px,1.05vw,14.5px);color:rgba(255,255,255,.85);line-height:1.45}
.s2 .stages-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin-bottom:16px}
.s2 .scard{background:rgba(16,35,68,.6);border:1px solid rgba(255,255,255,.1);border-radius:12px;padding:18px 20px;transition:all .3s ease;cursor:pointer}
.s2 .scard:hover,.s2 .scard.expanded{border-color:#73b62b;background:rgba(115,182,43,.06);transform:translateY(-2px)}
.s2 .snum{font-size:10px;font-weight:800;letter-spacing:2px;color:rgba(255,255,255,.45);text-transform:uppercase;margin-bottom:4px}
.s2 .stitle{font-size:15px;font-weight:900;letter-spacing:.5px;text-transform:uppercase;margin-bottom:4px}
.s2 .sdesc{font-size:12px;color:rgba(255,255,255,.7);line-height:1.4}
.s2 .principle-card{background:linear-gradient(90deg,rgba(115,182,43,.12),rgba(56,189,248,.1));border:1px solid rgba(115,182,43,.3);border-radius:12px;padding:14px 22px;margin-bottom:14px;display:flex;flex-direction:column;gap:4px}
.s2 .p-label{font-size:10.5px;font-weight:800;letter-spacing:2px;color:#73b62b;text-transform:uppercase}
.s2 .p-text{font-size:clamp(13px,1.15vw,16px);font-weight:700;color:#fff;line-height:1.4}
.s2 .distinction{display:flex;align-items:center;justify-content:space-between;background:rgba(0,0,0,.3);border:1px solid rgba(255,255,255,.12);border-radius:10px;padding:12px 22px}
.s2 .d-main{font-size:clamp(13.5px,1.2vw,17px);font-weight:900;color:#73b62b}
.s2 .d-sub{font-size:11.5px;color:rgba(255,255,255,.65);max-width:680px;text-align:right}

/* SLIDE 3: TRADING IS BECOMING MORE SYSTEMATIC */
.s3 .forces-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin:16px 0}
.s3 .fcard{background:rgba(16,35,68,.6);border:1px solid rgba(255,255,255,.1);border-radius:12px;padding:22px 18px;text-align:left;transition:all .3s ease;cursor:pointer}
.s3 .fcard:hover,.s3 .fcard.expanded{border-color:#73b62b;background:rgba(115,182,43,.06);transform:translateY(-3px)}
.s3 .f-icon{width:40px;height:40px;margin-bottom:12px;border-radius:10px;display:flex;align-items:center;justify-content:center;background:rgba(115,182,43,.12)}
.s3 .f-icon svg{width:22px;height:22px;stroke:#73b62b;fill:none;stroke-width:2}
.s3 .f-word{font-size:clamp(13px,1.2vw,16px);font-weight:900;letter-spacing:1px;text-transform:uppercase;margin-bottom:6px;color:#fff}
.s3 .f-line{font-size:11.5px;color:rgba(255,255,255,.7);line-height:1.45}
.s3 .concl{text-align:center;font-size:clamp(18px,2vw,30px);font-weight:900;letter-spacing:-.5px;margin-top:14px}
.s3 .concl .grn{color:#73b62b}
.s3 .srcnote{text-align:center;font-size:10px;color:rgba(255,255,255,.45);margin-top:4px}

/* SLIDE 4: WHAT IS AN ALGO */
.s4 .def-banner{background:rgba(56,189,248,.1);border:1px solid rgba(56,189,248,.25);border-radius:10px;padding:12px 20px;margin-bottom:16px;font-size:clamp(12.5px,1.1vw,15px);color:rgba(255,255,255,.9);line-height:1.45}
.s4 .pipe-wrap{background:rgba(0,0,0,.35);border:1px solid rgba(255,255,255,.1);border-radius:14px;padding:18px 24px;margin-bottom:16px}
.s4 .pipe{display:flex;align-items:center;gap:0}
.s4 .pnode{flex:1;background:rgba(255,255,255,.05);border:1px solid rgba(255,255,255,.1);border-radius:10px;padding:14px 10px;text-align:center;transition:all .3s}
.s4 .pnode.lit{border-color:#73b62b;background:rgba(115,182,43,.14);box-shadow:0 0 20px rgba(115,182,43,.25);transform:translateY(-3px)}
.s4 .pnode h5{font-size:12px;font-weight:900;letter-spacing:1px;text-transform:uppercase;margin-bottom:3px}
.s4 .pnode p{font-size:10px;color:rgba(255,255,255,.6);line-height:1.3}
.s4 .parrow{width:26px;display:flex;align-items:center;justify-content:center;color:rgba(115,182,43,.7);flex-shrink:0}
.s4 .parrow svg{width:16px;height:16px}
.s4 .pipe-note{text-align:center;font-size:11px;color:rgba(255,255,255,.55);margin-top:10px}
.s4 .callouts-grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.s4 .callout{background:rgba(16,35,68,.6);border-radius:10px;padding:16px 20px;border-left:4px solid #ef4444}
.s4 .callout.grn{border-left-color:#73b62b}
.s4 .c-head{font-size:12.5px;font-weight:900;letter-spacing:1px;text-transform:uppercase;margin-bottom:4px}
.s4 .c-body{font-size:11.5px;color:rgba(255,255,255,.7);line-height:1.4}

/* SLIDE 5: 5 ALGO MYTHS */
.s5 .myth-stage{position:relative;min-height:260px;display:flex;align-items:center;justify-content:center;margin:18px 0}
.s5 .myth-card-x{position:absolute;width:100%;max-width:820px;opacity:0;pointer-events:none;transition:all .5s cubic-bezier(.2,.8,.2,1);transform:translateY(16px) scale(.97);background:rgba(16,35,68,.75);border:1px solid rgba(255,255,255,.14);border-radius:16px;padding:26px 34px}
.s5 .myth-card-x.show{opacity:1;pointer-events:auto;transform:none}
.s5 .myth-head{text-align:center}
.s5 .myth-num{font-size:11px;letter-spacing:3px;font-weight:800;color:rgba(255,255,255,.5);text-transform:uppercase;margin-bottom:6px}
.s5 .myth-claim{font-size:clamp(19px,2.1vw,30px);font-weight:900;letter-spacing:-.8px;line-height:1.2}
.s5 .stamp{display:inline-block;padding:5px 16px;border-radius:6px;font-size:11px;font-weight:900;letter-spacing:2.5px;text-transform:uppercase;margin:10px 0}
.s5 .stamp.myth{background:rgba(239,68,68,.18);border:1.5px solid #ef4444;color:#ef4444;transform:rotate(-2deg)}
.s5 .stamp.real{background:rgba(115,182,43,.18);border:1.5px solid #73b62b;color:#73b62b;transform:rotate(1deg)}
.s5 .myth-sub{font-size:14px;color:rgba(255,255,255,.8);line-height:1.5;max-width:680px;margin:0 auto}
.s5 .myth-ctrl{display:flex;align-items:center;justify-content:center;gap:16px;margin-top:14px}
.s5 .m-btn{padding:8px 20px;border-radius:8px;border:1px solid rgba(255,255,255,.2);background:rgba(255,255,255,.06);color:#fff;font-size:11px;font-weight:800;cursor:pointer;transition:all .25s;letter-spacing:1px;text-transform:uppercase}
.s5 .m-btn:hover{background:rgba(115,182,43,.2);border-color:#73b62b}
.s5 .m-dots{display:flex;gap:8px}
.s5 .m-dot{width:8px;height:8px;border-radius:50%;background:rgba(255,255,255,.2);cursor:pointer;transition:all .25s}
.s5 .m-dot.on{background:#73b62b;transform:scale(1.35)}
.s5 .final-punch{text-align:center;margin-top:14px}
.s5 .backtest-quote{font-size:clamp(13px,1.2vw,17px);font-weight:700;color:#38bdf8;font-style:italic;margin-bottom:4px}
.s5 .auto-not-magic{font-size:clamp(17px,1.7vw,26px);font-weight:900;letter-spacing:-.5px}

/* SLIDE 6: AN IDEA IS NOT YET AN ALGO */
.s6 .quote-wrap{background:rgba(30,58,110,.25);border-left:4px solid #3b82f6;padding:12px 22px;border-radius:0 10px 10px 0;margin-bottom:16px}
.s6 .quote{font-size:clamp(16px,1.6vw,24px);font-weight:900;font-style:italic;color:#38bdf8;margin-bottom:3px}
.s6 .quote-sub{font-size:11.5px;color:rgba(255,255,255,.75);line-height:1.4}
.s6 .qgrid6{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin-bottom:16px}
.s6 .qcard{background:rgba(16,35,68,.6);border:1px solid rgba(56,189,248,.2);border-radius:12px;padding:16px 18px;cursor:pointer;transition:all .25s ease}
.s6 .qcard:hover,.s6 .qcard.expanded{border-color:#73b62b;background:rgba(115,182,43,.06);transform:translateY(-2px)}
.s6 .qnum{font-size:9.5px;font-weight:900;letter-spacing:1.8px;color:#73b62b;text-transform:uppercase;margin-bottom:3px}
.s6 .qtitle{font-size:13px;font-weight:800;letter-spacing:.5px;text-transform:uppercase;color:#fff;margin-bottom:3px}
.s6 .qdesc{font-size:11px;color:rgba(255,255,255,.7);line-height:1.4}
.s6 .amb{text-align:center;font-size:clamp(14px,1.35vw,19px);font-weight:800;color:rgba(255,255,255,.9)}
.s6 .amb .grn{color:#73b62b}

/* SLIDE 7: COMPLETE ARCHITECTURE */
.s7 .arch-flow{display:flex;flex-direction:column;align-items:center;gap:0;margin:14px 0}
.s7 .arch-row{display:flex;align-items:center;gap:0;width:100%;max-width:1180px}
.s7 .anode{flex:1;background:rgba(16,35,68,.7);border:1px solid rgba(255,255,255,.12);border-radius:12px;padding:14px 10px;text-align:center;position:relative;transition:all .35s;cursor:pointer}
.s7 .anode.lit,.s7 .anode.expanded{border-color:#73b62b;background:rgba(115,182,43,.12);box-shadow:0 0 20px rgba(115,182,43,.25);transform:scale(1.02)}
.s7 .anode h5{font-size:12px;font-weight:900;letter-spacing:1.5px;text-transform:uppercase;margin-bottom:3px}
.s7 .anode p{font-size:10px;color:rgba(255,255,255,.65);line-height:1.3}
.s7 .aarrow{width:28px;display:flex;align-items:center;justify-content:center;color:rgba(115,182,43,.6);flex-shrink:0}
.s7 .aarrow svg{width:15px;height:15px}
.s7 .aarrow.rot{transform:rotate(90deg)}
.s7 .loop-note{text-align:center;margin-top:14px;font-size:13px;font-weight:800;color:rgba(255,255,255,.75);letter-spacing:1px}
.s7 .loop-note .grn{color:#73b62b}

/* SLIDE 8: THE HARDEST PART */
.s8 .insight-banner{background:rgba(239,68,68,.09);border-left:4px solid #ef4444;padding:12px 20px;border-radius:0 10px 10px 0;margin-bottom:16px;font-size:clamp(12px,1.05vw,14.5px);color:rgba(255,255,255,.85);line-height:1.45}
.s8 .split{display:grid;grid-template-columns:1fr auto 1fr;gap:18px;align-items:center;margin-bottom:16px}
.s8 .half{text-align:left;padding:18px 22px;border-radius:12px}
.s8 .half.code{background:rgba(239,68,68,.07);border:1px solid rgba(239,68,68,.25)}
.s8 .half.proc{background:rgba(115,182,43,.08);border:1px solid rgba(115,182,43,.3)}
.s8 .half h4{font-size:clamp(16px,1.5vw,22px);font-weight:900;letter-spacing:1.5px;text-transform:uppercase;margin-bottom:4px}
.s8 .half.code h4{color:#ef4444}.s8 .half.proc h4{color:#73b62b}
.s8 .half p{font-size:12px;color:rgba(255,255,255,.7);line-height:1.45}
.s8 .vs-mid{font-size:18px;font-weight:900;color:rgba(255,255,255,.3)}
.s8 .chips6{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-bottom:16px}
.s8 .chip{padding:12px 14px;border-radius:10px;font-size:11.5px;font-weight:700;background:rgba(16,35,68,.6);border:1px solid rgba(255,255,255,.1);color:rgba(255,255,255,.8);cursor:pointer;transition:all .25s ease}
.s8 .chip:hover,.s8 .chip.expanded{border-color:#73b62b;background:rgba(115,182,43,.06)}
.s8 .chip strong{color:#fff;display:block;margin-bottom:3px;font-size:12px}
.s8 .hard-punch{text-align:center;font-size:clamp(15px,1.5vw,22px);font-weight:900;letter-spacing:-.5px}
.s8 .hard-punch .grn{color:#73b62b}

/* SLIDE 9: HUMAN VS MACHINE */
.s9 .hm-wrap{display:grid;grid-template-columns:1fr auto 1fr;gap:20px;align-items:stretch;margin:16px 0}
.s9 .hm-col{background:rgba(16,35,68,.65);border:1px solid rgba(255,255,255,.1);border-radius:14px;padding:22px 24px}
.s9 .hm-col.h{border-color:rgba(56,189,248,.3)}
.s9 .hm-col.m{border-color:rgba(115,182,43,.3)}
.s9 .hm-col h3{font-size:clamp(15px,1.4vw,20px);font-weight:900;letter-spacing:1.5px;text-transform:uppercase;margin-bottom:12px}
.s9 .hm-col.h h3{color:#38bdf8}.s9 .hm-col.m h3{color:#73b62b}
.s9 .hm-col ul{list-style:none}
.s9 .hm-col li{padding:8px 0;font-size:12px;color:rgba(255,255,255,.75);border-bottom:1px solid rgba(255,255,255,.06);display:flex;flex-direction:column;gap:2px;cursor:pointer}
.s9 .hm-col li:hover,.s9 .hm-col li.expanded{background:rgba(255,255,255,.02)}
.s9 .hm-col li:last-child{border-bottom:none}
.s9 .hm-col li strong{color:#fff;font-size:13px}
.s9 .hm-mid{display:flex;flex-direction:column;align-items:center;justify-content:center;gap:8px}
.s9 .hm-link{width:2px;height:45px;background:linear-gradient(180deg,#38bdf8,#73b62b)}
.s9 .hm-word{font-size:10.5px;font-weight:900;letter-spacing:2px;color:#fff;text-transform:uppercase}
.s9 .hm-lines{text-align:center;margin-top:14px}
.s9 .hm-line{font-size:clamp(13px,1.25vw,17px);font-weight:800;margin:3px 0}
.s9 .hm-line .blu{color:#38bdf8}.s9 .hm-line .grn{color:#73b62b}

/* SLIDE 10: CLIENT VALUE */
.s10 .val-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:16px 0}
.s10 .val{background:rgba(16,35,68,.6);border:1px solid rgba(255,255,255,.1);border-radius:12px;padding:18px 16px;text-align:left;cursor:pointer;transition:all .25s ease}
.s10 .val:hover,.s10 .val.expanded{border-color:#73b62b;background:rgba(115,182,43,.06);transform:translateY(-2px)}
.s10 .val-word{font-size:13.5px;font-weight:900;letter-spacing:1px;text-transform:uppercase;margin-bottom:3px;color:#73b62b}
.s10 .val-sub{font-size:11.5px;color:rgba(255,255,255,.7);line-height:1.4}
.s10 .val-final{text-align:center;font-size:clamp(17px,1.7vw,26px);font-weight:900;letter-spacing:-.5px;margin-top:14px}
.s10 .val-final .grn{color:#73b62b}
.s10 .val-note{text-align:center;font-size:11px;color:rgba(255,255,255,.5);margin-top:6px}

/* RESPONSIVE BREAKPOINT */
@media(max-width:1024px){
  .s3 .forces-grid{grid-template-columns:repeat(2,1fr)}
  .s6 .qgrid6{grid-template-columns:repeat(2,1fr)}
  .s8 .chips6{grid-template-columns:repeat(2,1fr)}
  .s10 .val-grid{grid-template-columns:repeat(2,1fr)}
  .s9 .hm-wrap{grid-template-columns:1fr}
  .s9 .hm-mid{flex-direction:row;padding:8px 0}
  .s9 .hm-link{width:40px;height:2px}
  .s8 .split{grid-template-columns:1fr}
  .s8 .vs-mid{text-align:center;padding:4px 0}
  .s2 .stages-grid{grid-template-columns:1fr}
  .footer{padding:0 3vw}
  .f-mid{display:none}
  .inner{padding:38px 4vw 56px}
}
</style>
</head>
<body>
<div class="deck" id="deck">
<div class="pbar" id="pbar" style="width:10%"></div>
<div class="ticker"><div class="ticker-track" id="tickerTrack"></div></div>

<!-- ON-SCREEN NAV BUTTONS -->
<button class="nav-arrow prev" id="btnPrev" aria-label="Previous Slide">
  <svg viewBox="0 0 24 24"><path d="M15 18l-6-6 6-6"></path></svg>
</button>
<button class="nav-arrow next" id="btnNext" aria-label="Next Slide">
  <svg viewBox="0 0 24 24"><path d="M9 18l6-6-6-6"></path></svg>
</button>

<!-- ========================================================
     SLIDE 1 (PPT PAGE 1): FROM STRATEGY TO AUTOMATED EXECUTION
======================================================== -->
<section class="slide hero s1 active">
<div class="bgimg"></div>
<div class="inner">
<img alt="SIHL" class="cine-logo" src="data:image/png;base64,__LOGO_B64__">
<div class="cine-kicker">EXPO CLIENT SESSION · SHAH INVESTOR\'S HOME LTD.</div>
<div class="cine-line1">FROM STRATEGY</div>
<div class="cine-line2">TO AUTOMATED</div>
<div class="cine-line3">EXECUTION</div>
<div class="cine-rule"></div>
<div class="cine-sub">Turning Trading Ideas into Rules, Signals, Risk Controls and Real-Time Execution</div>
<div class="cine-badges">
  <span class="c-badge">ALGORITHMIC TRADING</span>
  <span class="c-badge">FINANCIAL MARKETS</span>
  <span class="c-badge">SYSTEMATIC EXECUTION</span>
</div>
</div>
<div class="candles">
<div class="cnd up u1"></div><div class="cnd up u2"></div>
<div class="cnd dn d1"></div><div class="cnd up u3"></div>
<div class="cnd up u4"></div><div class="cnd dn d2"></div>
<div class="cnd up u5"></div>
</div>
</section>

<!-- ========================================================
     SLIDE 2 (PPT PAGE 2): THE HUMAN LAYER
======================================================== -->
<section class="slide s2">
<div class="inner">
<div class="kick">02 / The Human Layer</div>
<div class="h2">What Happens When a Trading Idea Has to Make Hundreds of Decisions Without Hesitation?</div>
<div class="top-box">
  <strong>The Human Layer:</strong> A trader develops a view. Experience, intuition, pattern recognition, and market judgment come together in a single decision. But markets don\'t pause. They demand consistency at speed, across hundreds of scenarios, simultaneously — with zero hesitation and zero emotion.
</div>
<div class="stages-grid">
  <div class="scard" onclick="toggleCard(this)">
    <div class="snum">01 / DISCOVERY</div>
    <div class="stitle" style="color:#38bdf8">Develop the Hypothesis</div>
    <div class="sdesc">Market logic, edge identification, contextual judgment.</div>
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">The trader brings unique domain expertise, macro perspective, and qualitative market context to isolate genuine, repeatable market inefficiencies.</div>
  </div>
  <div class="scard" onclick="toggleCard(this)">
    <div class="snum">02 / FORMALIZATION</div>
    <div class="stitle" style="color:#a78bfa">Define the Rules</div>
    <div class="sdesc">Every condition made explicit, repeatable, and testable.</div>
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">Translating subjective intuition into mathematical criteria: quantifiable triggers, dynamic position sizing, volatility filters, and uncompromised risk caps.</div>
  </div>
  <div class="scard" onclick="toggleCard(this)">
    <div class="snum">03 / DEPLOYMENT</div>
    <div class="stitle" style="color:#73b62b">Automate the Execution</div>
    <div class="sdesc">Systematic pipeline handles speed, scale, and discipline.</div>
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">Deterministic execution engines evaluate live ticks in milliseconds, eliminating manual latency, hesitation, second-guessing, and emotional fatigue.</div>
  </div>
</div>
<div class="principle-card">
  <div class="p-label">The Core Principle</div>
  <div class="p-text">Algo trading is not about replacing the trader. It is about systemising the trading process — encoding judgment into rules, rules into signals, and signals into disciplined, repeatable execution.</div>
</div>
<div class="distinction">
  <div class="d-main">The trader remains the architect. The algorithm is the operator.</div>
  <div class="d-sub">This distinction is fundamental. Strategy, hypothesis, and market context remain human decisions. What changes is the execution layer: faster, more consistent, auditable, and scale-ready.</div>
</div>
</div>
</section>

<!-- ========================================================
     SLIDE 3 (PPT PAGE 3): TRADING IS BECOMING MORE SYSTEMATIC
======================================================== -->
<section class="slide s3">
<div class="inner">
<div class="kick">03 / Market Evolution</div>
<div class="h2">Trading Is Becoming More Systematic</div>
<div class="sline">Four structural forces are reshaping how professional market participants operate — and why systematic approaches are no longer optional.</div>
<div class="forces-grid">
  <div class="fcard" onclick="toggleCard(this)">
    <div class="f-icon"><svg viewBox="0 0 24 24"><ellipse cx="12" cy="5" rx="9" ry="3"></ellipse><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"></path><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"></path></svg></div>
    <div class="f-word">More Market Data</div>
    <div class="f-line">Real-time feeds, alternative data sources, and global market access have expanded the information landscape beyond what any manual process can reliably absorb and act on.</div>
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">Manual processing cannot track multi-exchange order books, options surfaces, and cross-asset correlations simultaneously in real time.</div>
  </div>
  <div class="fcard" onclick="toggleCard(this)">
    <div class="f-icon"><svg viewBox="0 0 24 24"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"></polygon></svg></div>
    <div class="f-word">More Automation</div>
    <div class="f-line">API-based execution, direct market access, and lower-latency infrastructure have made programmatic trading accessible at institutional and professional levels alike.</div>
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">Modern broker APIs and co-located cloud execution enable desks to deploy scalable multi-account systematic execution seamlessly.</div>
  </div>
  <div class="fcard" onclick="toggleCard(this)">
    <div class="f-icon"><svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="3"></circle><path d="M12 1v4m0 14v4M4.22 4.22l2.83 2.83m9.9 9.9l2.83 2.83M1 9h4m14 0h4M4.22 19.78l2.83-2.83m9.9-9.9l2.83-2.83"></path></svg></div>
    <div class="f-word">More Complex Workflows</div>
    <div class="f-line">Quantitative analysis, multi-asset strategies, and dynamic risk management require structured, systematic workflows — not ad hoc decision-making.</div>
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">Complex hedges, multi-leg spreads, and volatility-parity allocations demand automated state machines rather than manual spreadsheets.</div>
  </div>
  <div class="fcard" onclick="toggleCard(this)">
    <div class="f-icon"><svg viewBox="0 0 24 24"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"></path></svg></div>
    <div class="f-word">More Regulatory Attention</div>
    <div class="f-line">SEBI\'s algorithmic trading framework, effective April 1, 2026, establishes formal requirements for firms using automated strategies — raising the bar for governance and compliance.</div>
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">Mandatory audit trails, pre-trade risk validations, automated kill switches, and structured strategy approvals are now institutional prerequisites.</div>
  </div>
</div>
<div class="concl">TRADING IS BECOMING <span class="grn">MORE SYSTEMATIC.</span></div>
<div class="srcnote">Source: SEBI Algorithmic Trading Regulations, 2026</div>
</div>
</section>

<!-- ========================================================
     SLIDE 4 (PPT PAGE 4): WHAT IS AN ALGO
======================================================== -->
<section class="slide s4">
<div class="inner">
<div class="kick">04 / Operational Definition</div>
<div class="h2">Algo Trading ≠ A Robot That Predicts the Market</div>
<div class="def-banner">
  <strong>Formal Definition:</strong> Algorithmic trading is the use of predefined computational rules to analyse information, generate trading decisions and/or automate order execution.
</div>
<div class="pipe-wrap">
  <div class="pipe" id="s4pipe">
    <div class="pnode" data-i="0"><h5>Market Data</h5><p>Real-time tick feeds</p></div>
    <div class="parrow"><svg fill="none" stroke="currentColor" stroke-width="2.5" viewBox="0 0 24 24"><path d="M5 12h14M12 5l7 7-7 7"></path></svg></div>
    <div class="pnode" data-i="1"><h5>Strategy Logic</h5><p>Trading hypothesis</p></div>
    <div class="parrow"><svg fill="none" stroke="currentColor" stroke-width="2.5" viewBox="0 0 24 24"><path d="M5 12h14M12 5l7 7-7 7"></path></svg></div>
    <div class="pnode" data-i="2"><h5>Decision Rules</h5><p>Objective conditions</p></div>
    <div class="parrow"><svg fill="none" stroke="currentColor" stroke-width="2.5" viewBox="0 0 24 24"><path d="M5 12h14M12 5l7 7-7 7"></path></svg></div>
    <div class="pnode" data-i="3"><h5>Risk Engine</h5><p>Hard limits & sizing</p></div>
    <div class="parrow"><svg fill="none" stroke="currentColor" stroke-width="2.5" viewBox="0 0 24 24"><path d="M5 12h14M12 5l7 7-7 7"></path></svg></div>
    <div class="pnode" data-i="4"><h5>Execution</h5><p>Routing & audit log</p></div>
  </div>
  <div class="pipe-note">The Actual Pipeline: Each stage is deterministic, rule-based, and auditable. There is no prediction embedded in the pipeline — only logic applied to information.</div>
</div>
<div class="callouts-grid">
  <div class="callout" onclick="toggleCard(this)">
    <div class="c-head" style="color:#ef4444">Automation ≠ Prediction</div>
    <div class="c-body">The system executes rules. It does not forecast future prices or guarantee outcomes. It tests incoming data against predefined statistical edges.</div>
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">Algos do not attempt to guess where the market goes; they systematically trade when current conditions present an asymmetric risk-reward ratio.</div>
  </div>
  <div class="callout grn" onclick="toggleCard(this)">
    <div class="c-head" style="color:#73b62b">Automation ≠ Risk Elimination</div>
    <div class="c-body">Market risk remains. Automation enforces discipline — it does not remove uncertainty. Risk is controlled through non-negotiable hardcoded rules.</div>
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">Losses are part of any real market edge. Automation ensures losses never spiral out of control due to emotional denial or stubbornness.</div>
  </div>
</div>
</div>
</section>

<!-- ========================================================
     SLIDE 5 (PPT PAGE 5): 5 ALGO TRADING MYTHS
======================================================== -->
<section class="slide s5">
<div class="inner">
<div class="kick">05 / Market Realities</div>
<div class="h2" style="text-align:center">5 Algo Trading Myths & Realities</div>
<div class="sline" style="text-align:center;margin:0 auto 12px">Misconceptions about algorithmic trading are widespread — even among experienced market participants. Addressing them directly is essential before evaluating any systematic approach.</div>
<div class="myth-stage" id="mythStage"></div>
<div class="myth-ctrl" id="mythCtrl">
  <button class="m-btn" onclick="prevMyth()">← Prev Myth</button>
  <div class="m-dots" id="mythDots"></div>
  <button class="m-btn" onclick="nextMyth()">Next Myth →</button>
</div>
<div class="final-punch" id="mythFinal">
  <div class="backtest-quote">“A backtest is evidence about historical assumptions — not a guarantee about the future.”</div>
  <div class="auto-not-magic">AUTOMATION IS <span style="color:#ef4444">NOT MAGIC.</span></div>
</div>
</div>
</section>

<!-- ========================================================
     SLIDE 6 (PPT PAGE 6): AN IDEA IS NOT YET AN ALGO
======================================================== -->
<section class="slide s6">
<div class="inner">
<div class="kick">06 / Strategy Engineering</div>
<div class="h2">An Idea Is Not Yet an Algo</div>
<div class="quote-wrap">
  <div class="quote">The Human Idea: “Buy pullbacks in an uptrend.”</div>
  <div class="quote-sub">Intuitive. Logical. Directionally sound. But entirely unexecutable by a machine as stated. Every word — <strong>buy, pullback, uptrend</strong> — conceals a decision that must be made explicit before a system can act on it.</div>
</div>
<div class="qgrid6">
  <div class="qcard" onclick="toggleCard(this)">
    <div class="qnum">01 · DECISION AREA</div>
    <div class="qtitle">Define the Trend</div>
    <div class="qdesc">Moving average? Slope? Duration? Which timeframe constitutes a valid trend?</div>
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">Is it 20 EMA > 50 EMA on 15m? Or higher swing pivots on hourly? A machine requires exact mathematical parameters.</div>
  </div>
  <div class="qcard" onclick="toggleCard(this)">
    <div class="qnum">02 · DECISION AREA</div>
    <div class="qtitle">Define the Pullback</div>
    <div class="qdesc">Percentage retracement? Time-based correction? Volume signature?</div>
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">Does it mean a 38.2% Fibonacci retracement, a 2-standard-deviation Bollinger squeeze, or 3 consecutive lower closes?</div>
  </div>
  <div class="qcard" onclick="toggleCard(this)">
    <div class="qnum">03 · DECISION AREA</div>
    <div class="qtitle">Define Confirmation</div>
    <div class="qdesc">What signal triggers entry? Price action, momentum, volume — or a combination?</div>
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">Do you require a reversal pinbar close, RSI bullish divergence, or an aggressive limit book order flow imbalance?</div>
  </div>
  <div class="qcard" onclick="toggleCard(this)">
    <div class="qnum">04 · DECISION AREA</div>
    <div class="qtitle">Define Risk</div>
    <div class="qdesc">Where is the stop loss? How is position size calculated relative to account risk?</div>
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">Is the stop loss anchored at swing low or 1.5x ATR? Is sizing fixed lot, percentage equity, or volatility-parity weighted?</div>
  </div>
  <div class="qcard" onclick="toggleCard(this)">
    <div class="qnum">05 · DECISION AREA</div>
    <div class="qtitle">Define Entry & Exit</div>
    <div class="qdesc">Exact price or order type? Profit target, time-based, or trailing exit?</div>
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">Do you exit on 1:2 R:R, an opposite momentum trigger, a trailing supertrend, or close positions intraday at 3:15 PM?</div>
  </div>
  <div class="qcard" onclick="toggleCard(this)">
    <div class="qnum">06 · DECISION AREA</div>
    <div class="qtitle">Define Execution</div>
    <div class="qdesc">Market order or limit? What slippage tolerance is acceptable?</div>
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">Do you cross the spread aggressively, post passive join orders, or slice large blocks using VWAP/TWAP algorithms?</div>
  </div>
</div>
<div class="amb">Every ambiguity becomes a decision point. Every decision point must be <span class="grn">explicit</span>.</div>
</div>
</section>

<!-- ========================================================
     SLIDE 7 (PPT PAGE 7): COMPLETE ARCHITECTURE
======================================================== -->
<section class="slide s7">
<div class="inner">
<div class="kick">07 / System Architecture</div>
<div class="h2">From Strategy to Automated Execution: <span class="grn">Seven Components</span></div>
<div class="sline">The complete architecture of a systematic trading system — seven interconnected components, each essential, none optional.</div>
<div class="arch-flow" id="archFlow">
  <div class="arch-row">
    <div class="anode" data-i="0" onclick="toggleCard(this)">
      <h5>Strategy</h5><p>Hypothesis, market logic, repeatable edge</p>
      <div class="exp-btn">+ Details</div>
      <div class="exp-detail">The foundation everything else is built upon. Uncompromising economic logic.</div>
    </div>
    <div class="aarrow"><svg fill="none" stroke="currentColor" stroke-width="2.5" viewBox="0 0 24 24"><path d="M5 12h14M12 5l7 7-7 7"></path></svg></div>
    <div class="anode" data-i="1" onclick="toggleCard(this)">
      <h5>Data</h5><p>Quality, timestamps, validation, clean sourcing</p>
      <div class="exp-btn">+ Details</div>
      <div class="exp-detail">Survivorship-bias-free sourcing, split/dividend adjustments, tick accuracy.</div>
    </div>
    <div class="aarrow"><svg fill="none" stroke="currentColor" stroke-width="2.5" viewBox="0 0 24 24"><path d="M5 12h14M12 5l7 7-7 7"></path></svg></div>
    <div class="anode" data-i="2" onclick="toggleCard(this)">
      <h5>Rules</h5><p>Objective, repeatable, testable logic</p>
      <div class="exp-btn">+ Details</div>
      <div class="exp-detail">Decision logic coded as strict algorithms — not judgment, not intuition.</div>
    </div>
  </div>
  <div class="aarrow rot" style="align-self:flex-end;margin-right:80px"><svg fill="none" stroke="currentColor" stroke-width="2.5" viewBox="0 0 24 24"><path d="M5 12h14M12 5l7 7-7 7"></path></svg></div>
  <div class="arch-row">
    <div class="anode" data-i="6" onclick="toggleCard(this)">
      <h5>Monitoring</h5><p>PnL tracking, error detection, alerts</p>
      <div class="exp-btn">+ Details</div>
      <div class="exp-detail">Heartbeat checks, broker position reconciliation, real-time telemetry.</div>
    </div>
    <div class="aarrow"><svg fill="none" stroke="currentColor" stroke-width="2.5" style="transform:rotate(180deg)" viewBox="0 0 24 24"><path d="M5 12h14M12 5l7 7-7 7"></path></svg></div>
    <div class="anode" data-i="5" onclick="toggleCard(this)">
      <h5>Execution</h5><p>API routing, fill management, slippage</p>
      <div class="exp-btn">+ Details</div>
      <div class="exp-detail">Low-latency API integration, order routing, queue position management.</div>
    </div>
    <div class="aarrow"><svg fill="none" stroke="currentColor" stroke-width="2.5" style="transform:rotate(180deg)" viewBox="0 0 24 24"><path d="M5 12h14M12 5l7 7-7 7"></path></svg></div>
    <div class="anode" data-i="4" onclick="toggleCard(this)">
      <h5>Signal</h5><p>Entry conditions, exit filters & confirmation</p>
      <div class="exp-btn">+ Details</div>
      <div class="exp-detail">Deterministic trigger firing and regime filters preventing whipsaws.</div>
    </div>
    <div class="aarrow"><svg fill="none" stroke="currentColor" stroke-width="2.5" style="transform:rotate(180deg)" viewBox="0 0 24 24"><path d="M5 12h14M12 5l7 7-7 7"></path></svg></div>
    <div class="anode" data-i="3" onclick="toggleCard(this)">
      <h5>Risk</h5><p>Position sizing, stops, drawdown controls</p>
      <div class="exp-btn">+ Details</div>
      <div class="exp-detail">Position sizing, exposure limits, and drawdown controls applied automatically.</div>
    </div>
  </div>
</div>
<div class="loop-note">Systematic Trading Is a <span class="grn">LOOP</span> — Not a One-Time Setup.</div>
</div>
</section>

<!-- ========================================================
     SLIDE 8 (PPT PAGE 8): THE HARDEST PART
======================================================== -->
<section class="slide s8">
<div class="inner">
<div class="kick">08 / Implementation Reality</div>
<div class="h2">The Hardest Part Isn\'t Writing the <span style="color:#ef4444">Code</span></div>
<div class="insight-banner">
  <strong>The Core Insight:</strong> Most firms approach algo trading as a technology problem. In practice, it is a <strong>process definition problem</strong>. Most automation problems start with an ambiguous trading process — not with the programming language. Getting the code right is achievable in weeks. Getting strategy definition, data infrastructure, and risk framework right takes sustained, disciplined effort.
</div>
<div class="split">
  <div class="half code">
    <h4>CODE (Technology)</h4>
    <p>Implements the logic. Necessary, but not sufficient. Achievable in weeks with standard libraries.</p>
  </div>
  <div class="vs-mid">VS</div>
  <div class="half proc">
    <h4>PROCESS (The Edge)</h4>
    <p>Defines the system. Where the genuine edge lives. Makes automation reliable and robust over time.</p>
  </div>
</div>
<div class="chips6">
  <div class="chip" onclick="toggleCard(this)">
    <strong>Strategy Definition</strong>Is the trading logic actually repeatable and testable? Can it be expressed as objective rules?
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">Statistical testing across multiple market regimes to verify positive expected value.</div>
  </div>
  <div class="chip" onclick="toggleCard(this)">
    <strong>Data Quality</strong>Survivorship-bias-free, properly timestamped, validated data is non-negotiable.
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">Garbage in, garbage out. Without institutional data integrity, backtests are meaningless.</div>
  </div>
  <div class="chip" onclick="toggleCard(this)">
    <strong>Risk Framework</strong>How do you size positions, limit exposure, and control drawdown automatically?
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">Hardcoded rules that limit portfolio correlation and enforce automatic kill switches.</div>
  </div>
  <div class="chip" onclick="toggleCard(this)">
    <strong>Signal Engineering</strong>How do you translate conceptual logic into precise, executable conditions?
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">Eliminating lookahead bias and state race conditions in signal calculation engines.</div>
  </div>
  <div class="chip" onclick="toggleCard(this)">
    <strong>Execution Design</strong>How do you handle slippage, partial fills, and market impact in live conditions?
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">Smart order routing, spread-crossing logic, and managing queue priority on exchanges.</div>
  </div>
  <div class="chip" onclick="toggleCard(this)">
    <strong>Ongoing Monitoring</strong>How do you detect, in real time, when strategy assumptions are no longer valid?
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">Tracking alpha decay and structural volatility regime shifts in production.</div>
  </div>
</div>
<div class="hard-punch">Technology enables automation. Process definition makes automation <span class="grn">reliable.</span></div>
</div>
</section>

<!-- ========================================================
     SLIDE 9 (PPT PAGE 9): HUMAN VS MACHINE
======================================================== -->
<section class="slide s9">
<div class="inner">
<div class="kick">09 / Collaboration Model</div>
<div class="h2">The Future Isn\'t Human vs. Machine</div>
<div class="sline">Human Judgement + Machine Consistency = Sustainable Systematic Trading</div>
<div class="hm-wrap">
  <div class="hm-col h">
    <h3>HUMAN LAYER (Decides)</h3>
    <ul>
      <li onclick="toggleCard(this)">
        <strong>Strategy & Hypothesis</strong><span>Market context, edge identification, and the logic that drives the system.</span>
        <div class="exp-btn">+ Details</div>
        <div class="exp-detail">Humans formulate the economic hypothesis and recognize macroeconomic catalysts.</div>
      </li>
      <li onclick="toggleCard(this)">
        <strong>Research & Assumptions</strong><span>What the strategy assumes about markets, conditions, and behaviour.</span>
        <div class="exp-btn">+ Details</div>
        <div class="exp-detail">Validating behavioral edges and verifying regime robustness across cycles.</div>
      </li>
      <li onclick="toggleCard(this)">
        <strong>Governance & Oversight</strong><span>Setting boundaries, reviewing performance, and maintaining accountability.</span>
        <div class="exp-btn">+ Details</div>
        <div class="exp-detail">Defining capital allocations, risk budgets, and regulatory compliance standards.</div>
      </li>
      <li onclick="toggleCard(this)">
        <strong>Adapt or Stop</strong><span>Deciding when assumptions have changed and strategy must evolve or retire.</span>
        <div class="exp-btn">+ Details</div>
        <div class="exp-detail">Human wisdom knows when an edge has decayed and when to pause execution.</div>
      </li>
    </ul>
  </div>
  <div class="hm-mid">
    <div class="hm-link"></div>
    <div class="hm-word">Partnership</div>
    <div class="hm-link"></div>
  </div>
  <div class="hm-col m">
    <h3>MACHINE LAYER (Executes)</h3>
    <ul>
      <li onclick="toggleCard(this)">
        <strong>Data Processing</strong><span>Real-time data ingestion, rule evaluation, and signal computation at scale.</span>
        <div class="exp-btn">+ Details</div>
        <div class="exp-detail">Processing millions of market ticks per second across thousands of instruments.</div>
      </li>
      <li onclick="toggleCard(this)">
        <strong>Signal Generation</strong><span>Position sizing and entry/exit signal execution with no emotional interference.</span>
        <div class="exp-btn">+ Details</div>
        <div class="exp-detail">Evaluating boolean triggers deterministically without greed or fear.</div>
      </li>
      <li onclick="toggleCard(this)">
        <strong>Order Execution</strong><span>Millisecond-level order routing, fill management, and trade confirmation.</span>
        <div class="exp-btn">+ Details</div>
        <div class="exp-detail">Executing with precision, managing partial fills, and minimizing market impact.</div>
      </li>
      <li onclick="toggleCard(this)">
        <strong>Consistency at Scale</strong><span>The same logic, applied identically, across every asset, session, and condition.</span>
        <div class="exp-btn">+ Details</div>
        <div class="exp-detail">Zero hesitation on trade #1 or trade #10,000. Relentless execution discipline.</div>
      </li>
    </ul>
  </div>
</div>
<div class="hm-lines">
  <div class="hm-line"><span class="blu">Partnership is the model. The human defines what to do.</span></div>
  <div class="hm-line"><span class="grn">The machine ensures it is done exactly, every time.</span></div>
</div>
</div>
</section>

<!-- ========================================================
     SLIDE 10 (PPT PAGE 10): CLIENT VALUE & GOVERNANCE
======================================================== -->
<section class="slide s10">
<div class="inner">
<div class="kick">10 / Institutional Value</div>
<div class="h2">What Clients Actually Gain From Automation</div>
<div class="sline">Automation addresses specific, measurable gaps in manual trading processes. These are the genuine operational advantages — independent of any claims about investment performance.</div>
<div class="val-grid">
  <div class="val" onclick="toggleCard(this)">
    <div class="val-word">Consistency</div>
    <div class="val-sub">Execute the same logic every time, without emotion, fatigue, or deviation.</div>
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">Eliminates subjective doubt and panic. The rulebook is followed to the letter on every execution.</div>
  </div>
  <div class="val" onclick="toggleCard(this)">
    <div class="val-word">Speed</div>
    <div class="val-sub">React to market conditions in milliseconds — not minutes — without manual intervention.</div>
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">Captures opportunities before pricing inefficiencies vanish or spreads widen against you.</div>
  </div>
  <div class="val" onclick="toggleCard(this)">
    <div class="val-word">Scalability</div>
    <div class="val-sub">Run the same strategy across multiple assets, timeframes, or accounts simultaneously.</div>
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">Seamlessly trade across 50 instruments or 100 client accounts without operational chaos.</div>
  </div>
  <div class="val" onclick="toggleCard(this)">
    <div class="val-word">Risk Discipline</div>
    <div class="val-sub">Apply position sizing and stop losses automatically, without exception or override.</div>
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">Protects capital against catastrophic outlier events with non-negotiable automated stops.</div>
  </div>
  <div class="val" onclick="toggleCard(this)">
    <div class="val-word">Auditability</div>
    <div class="val-sub">Every decision and trade is logged, traceable, and explainable — fully compliant.</div>
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">Complete timestamped audit trails satisfying institutional governance and SEBI requirements.</div>
  </div>
  <div class="val" onclick="toggleCard(this)">
    <div class="val-word">Operational Efficiency</div>
    <div class="val-sub">Reduce manual work, execution errors, and operational overhead across lifecycle.</div>
    <div class="exp-btn">+ Details</div>
    <div class="exp-detail">Eliminates fat-finger typing mistakes, manual reconciliation headaches, and desk overhead.</div>
  </div>
</div>
<div class="val-final">AUTOMATION IMPROVES THE <span class="grn">EXECUTION PROCESS.</span></div>
<div class="val-note">It does not guarantee investment performance. Market risk remains present in all strategies.</div>
</div>
</section>

</div>

<!-- BOTTOM INSTITUTIONAL FOOTER -->
<div class="footer">
  <div class="f-brand">
    <img alt="SIHL" src="data:image/png;base64,__LOGO_B64__">
    <span>Execution Architecture</span>
  </div>
  <div class="f-mid" id="fmid">EXPO CLIENT SESSION</div>
  <div class="f-right">
    <span>SIHL RESEARCH</span>
    <span>FINBRIDGE EXPO 2026</span>
    <span>SEBI COMPLIANT</span>
  </div>
</div>

<!-- SLIDE COUNTER & DOTS -->
<div class="scounter">
  <span class="cur" id="cnum">01</span>
  <span class="sep"></span>
  <span>10</span>
</div>
<div class="ndots" id="ndots"></div>
<div class="shint">USE ARROW KEYS OR SWIPE</div>

<script>
/* PRESENTATION CONTROLLER */
var slides = document.querySelectorAll('.slide');
var ndots = document.getElementById('ndots');
var pbar = document.getElementById('pbar');
var cnum = document.getElementById('cnum');
var fmid = document.getElementById('fmid');
var current = 0;

var tks = ['STRATEGY → EXECUTION','DATA → RISK → DISCIPLINE','EXPO 2026','SIHL','ALGORITHMIC TRADING','PROCESS OVER PREDICTION','CONSISTENCY & SPEED','SEBI 2026 COMPLIANT'];
var th = '';
for (var i = 0; i < tks.length; i++) th += '<span class="tk">' + tks[i] + '</span>';
document.getElementById('tickerTrack').innerHTML = th + th;

var titles = [
  '01 / STRATEGY TO EXECUTION',
  '02 / THE HUMAN LAYER',
  '03 / TRADING IS BECOMING SYSTEMATIC',
  '04 / WHAT IS AN ALGO',
  '05 / 5 ALGO MYTHS & REALITIES',
  '06 / AN IDEA IS NOT YET AN ALGO',
  '07 / SEVEN-PART ARCHITECTURE',
  '08 / THE HARDEST PART',
  '09 / HUMAN VS MACHINE',
  '10 / CLIENT VALUE & GOVERNANCE'
];

for (var i = 0; i < slides.length; i++) {
  var d = document.createElement('button');
  d.className = 'ndot' + (i === 0 ? ' on' : '');
  d.setAttribute('data-i', i);
  d.setAttribute('aria-label', 'Go to slide ' + (i + 1));
  d.onclick = function() {
    go(parseInt(this.getAttribute('data-i')));
  };
  ndots.appendChild(d);
}

function go(n) {
  if (n === current) return;
  slides[current].classList.remove('active');
  current = (n + slides.length) % slides.length;
  slides[current].classList.add('active');
  var ds = ndots.children;
  for (var i = 0; i < ds.length; i++) {
    ds[i].classList.toggle('on', i === current);
  }
  pbar.style.width = ((current + 1) / slides.length * 100) + '%';
  cnum.textContent = String(current + 1).padStart(2, '0');
  fmid.textContent = titles[current];
  if (current === 4) resetMyth();
  if (current === 3) startPipe();
  if (current === 6) startArch();
}

function next() {
  go(current + 1);
}

function prev() {
  go(current - 1);
}

document.getElementById('btnNext').addEventListener('click', function(e) {
  e.stopPropagation();
  next();
});

document.getElementById('btnPrev').addEventListener('click', function(e) {
  e.stopPropagation();
  prev();
});

document.addEventListener('keydown', function(e) {
  if (e.key === 'ArrowRight' || e.key === ' ' || e.key === 'PageDown' || e.key === 'Enter') {
    e.preventDefault();
    next();
  }
  if (e.key === 'ArrowLeft' || e.key === 'PageUp' || e.key === 'Backspace') {
    e.preventDefault();
    prev();
  }
});

var tx = 0;
document.addEventListener('touchstart', function(e) {
  tx = e.changedTouches[0].screenX;
}, { passive: true });

document.addEventListener('touchend', function(e) {
  var d = tx - e.changedTouches[0].screenX;
  if (Math.abs(d) > 40) {
    if (d > 0) next();
    else prev();
  }
}, { passive: true });

document.querySelector('.deck').addEventListener('click', function(e) {
  if (e.target.closest('button') || e.target.closest('.anode') || e.target.closest('.pnode') || e.target.closest('.qcard') || e.target.closest('.m-btn') || e.target.closest('.m-dot') || e.target.closest('.nav-arrow') || e.target.closest('.fcard') || e.target.closest('.scard') || e.target.closest('.chip') || e.target.closest('.val') || e.target.closest('.callout') || e.target.closest('li') || e.target.closest('.exp-btn')) {
    return;
  }
  next();
});

/* CARD EXPANSION */
function toggleCard(el) {
  var wasExpanded = el.classList.contains('expanded');
  el.classList.toggle('expanded');
  var btn = el.querySelector('.exp-btn');
  if (btn) {
    btn.textContent = wasExpanded ? '+ Details' : '− Collapse';
  }
}

/* S4 PIPELINE ANIMATION */
var pipeNodes = document.querySelectorAll('#s4pipe .pnode');
var pipeTimer = null;
function startPipe() {
  if (pipeTimer) clearInterval(pipeTimer);
  for (var i = 0; i < pipeNodes.length; i++) pipeNodes[i].classList.remove('lit');
  var i = 0;
  pipeTimer = setInterval(function() {
    for (var j = 0; j < pipeNodes.length; j++) pipeNodes[j].classList.remove('lit');
    if (i < pipeNodes.length) {
      pipeNodes[i].classList.add('lit');
      i++;
    } else {
      i = 0;
    }
  }, 600);
}

/* S5 MYTH MACHINE */
var myths = [
  { n: 'MYTH 01', claim: 'ALGO = GUARANTEED PROFIT', type: 'myth', sub: 'Misconception: Algos are money-printing machines that eliminate risk.' },
  { n: 'MYTH 02', claim: 'ALGO = HIGH-FREQUENCY ONLY', type: 'myth', sub: 'Misconception: Algos are only for nanosecond latency high-frequency trading.' },
  { n: 'MYTH 03', claim: 'ALGO = MUST USE AI', type: 'myth', sub: 'Misconception: You must use black-box neural networks or deep learning.' },
  { n: 'MYTH 04', claim: 'DEPLOY ONCE AND FORGET', type: 'myth', sub: 'Misconception: Once automated, you can walk away and let it run forever.' },
  { n: 'MYTH 05', claim: 'CODE = THE STRATEGY', type: 'myth', sub: 'Misconception: Writing software code is where the trading edge lives.' }
];

var realities = [
  { n: 'REALITY 01', claim: 'ALGO = SYSTEMATIC PROCESS', type: 'real', sub: 'Reality: Algo = systematic process. Markets remain uncertain, and losses are possible in any strategy.' },
  { n: 'REALITY 02', claim: 'ANY TIMEFRAME & SCALE', type: 'real', sub: 'Reality: Algorithmic approaches work at any timeframe and any scale — from intraday to multi-week strategies.' },
  { n: 'REALITY 03', claim: 'RULES COME FIRST', type: 'real', sub: 'Reality: Algo uses rules. AI is one optional tool, not a prerequisite or a requirement.' },
  { n: 'REALITY 04', claim: 'CONTINUOUS MONITORING REQUIRED', type: 'real', sub: 'Reality: All algos require continuous monitoring, review, and adaptation as market conditions evolve.' },
  { n: 'REALITY 05', claim: 'CODE IS IMPLEMENTATION, STRATEGY IS LOGIC', type: 'real', sub: 'Reality: Code is the implementation. Strategy is the logic. Without sound logic, the best code produces poor results.' }
];

var mythIdx = 0;
var mythPhase = 0;
var mythTimer = null;

function buildMyth() {
  var stage = document.getElementById('mythStage');
  var html = '';
  for (var i = 0; i < myths.length; i++) {
    html += '<div class="myth-card-x" data-i="' + i + '">';
    html += '<div class="myth-head"><div class="myth-num">' + myths[i].n + '</div>';
    html += '<div class="myth-claim">' + myths[i].claim + '</div>';
    html += '<div class="stamp myth">MYTH</div>';
    html += '<div class="myth-sub">' + myths[i].sub + '</div></div></div>';
    
    html += '<div class="myth-card-x" data-r="' + i + '">';
    html += '<div class="myth-head"><div class="myth-num" style="color:#73b62b">' + realities[i].n + '</div>';
    html += '<div class="myth-claim" style="color:#73b62b">' + realities[i].claim + '</div>';
    html += '<div class="stamp real">REALITY</div>';
    html += '<div class="myth-sub">' + realities[i].sub + '</div></div></div>';
  }
  stage.innerHTML = html;
  var dots = document.getElementById('mythDots');
  dots.innerHTML = '';
  for (var i = 0; i < myths.length; i++) {
    var d = document.createElement('div');
    d.className = 'm-dot' + (i === 0 ? ' on' : '');
    d.setAttribute('data-i', i);
    d.onclick = function() {
      jumpMyth(parseInt(this.getAttribute('data-i')));
    };
    dots.appendChild(d);
  }
}

function showMyth(i, phase) {
  var cards = document.querySelectorAll('.myth-card-x');
  for (var j = 0; j < cards.length; j++) cards[j].classList.remove('show');
  if (phase === 0) {
    var m = document.querySelector('.myth-card-x[data-i="' + i + '"]');
    if (m) m.classList.add('show');
  } else {
    var r = document.querySelector('.myth-card-x[data-r="' + i + '"]');
    if (r) r.classList.add('show');
  }
  var dots = document.getElementById('mythDots').children;
  for (var j = 0; j < dots.length; j++) dots[j].classList.toggle('on', j === i);
}

function resetMyth() {
  mythIdx = 0;
  mythPhase = 0;
  buildMyth();
  showMyth(0, 0);
  startMythTimer();
}

function startMythTimer() {
  if (mythTimer) clearInterval(mythTimer);
  mythTimer = setInterval(function() {
    mythPhase++;
    if (mythPhase > 1) {
      mythPhase = 0;
      mythIdx++;
    }
    if (mythIdx >= myths.length) {
      mythIdx = 0;
      mythPhase = 0;
    }
    showMyth(mythIdx, mythPhase);
  }, 2600);
}

function nextMyth() {
  if (mythTimer) clearInterval(mythTimer);
  mythPhase++;
  if (mythPhase > 1) {
    mythPhase = 0;
    mythIdx++;
  }
  if (mythIdx >= myths.length) mythIdx = 0;
  showMyth(mythIdx, mythPhase);
  startMythTimer();
}

function prevMyth() {
  if (mythTimer) clearInterval(mythTimer);
  mythPhase--;
  if (mythPhase < 0) {
    mythPhase = 1;
    mythIdx--;
  }
  if (mythIdx < 0) mythIdx = myths.length - 1;
  showMyth(mythIdx, mythPhase);
  startMythTimer();
}

function jumpMyth(i) {
  if (mythTimer) clearInterval(mythTimer);
  mythIdx = i;
  mythPhase = 0;
  showMyth(i, 0);
  startMythTimer();
}

/* S7 ARCHITECTURE ANIMATION */
var archNodes = document.querySelectorAll('#archFlow .anode');
var archTimer = null;
function startArch() {
  if (archTimer) clearInterval(archTimer);
  for (var i = 0; i < archNodes.length; i++) archNodes[i].classList.remove('lit');
  var order = [0, 1, 2, 3, 4, 5, 6];
  var i = 0;
  archTimer = setInterval(function() {
    for (var j = 0; j < archNodes.length; j++) archNodes[j].classList.remove('lit');
    if (i < order.length) {
      var node = document.querySelector('#archFlow .anode[data-i="' + order[i] + '"]');
      if (node) node.classList.add('lit');
      i++;
    } else {
      i = 0;
    }
  }, 500);
}

/* INITIALIZATION */
buildMyth();
showMyth(0, 0);
startPipe();
</script>
</body>
</html>
'''

final_html = html_content.replace('__LOGO_B64__', LOGO_B64).replace('__BG_B64__', BG_B64)

with open(r'e:\FINBRIDGE EXPO\SIHL_Cinematic_Presentation.html', 'w', encoding='utf-8') as f:
    f.write(final_html)

print('Generated 10-slide SIHL_Cinematic_Presentation.html successfully! Size:', len(final_html))
