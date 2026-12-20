// ── SMS-LIFE piano v2: complex stereo partial knots on a log-time axis, measured from SalamanderGrandPiano-V3+20200602.sf2 ──
// 1 zones, 28 partials × 12 knots × (L.re,R.re,L.im,R.im) + 7 residual M/S bands = 95 uvec4.
// Architecture of ShaderToy sfcXRn ('Moonlight Sonata' piano); data from a direct LS fit of Salamander.
const int SMS_NZ = 1;
#define SMS_KS 0.9192601
#define SMS_VEL_GAMMA 2.4681
#ifndef SMS_BANDS
#define SMS_BANDS 1   // residual M/S bands (hammer hash 6-21 kHz, 20-80 Hz thump)
#endif
const vec4 smsZ[SMS_NZ] = vec4[](vec4(60.,0.,28.,84.));
const vec4 smsZE[SMS_NZ] = vec4[](vec4(0.0009765625,0.0009765625,0.0009765625,1.0));
const vec4 smsZG[SMS_NZ] = vec4[](vec4(2.388433,-1.961272,0.003749608,-0.0));
const float smsF[28] = float[](261.506,523.0778,785.5032,1048.276,1312.391,1577.514,1843.51,2111.179,2381.35,2653.846,2926.679,3202.193,3480.801,3765.283,4052.484,4338.917,4628.813,4925.253,5223.187,5526.742,5832.743,6144.655,6458.929,6779.528,7107.268,7533.389,7795.494,8138.815);
const float smsS[28] = float[](2.8941e-01,2.5863e-01,6.7795e-02,6.7922e-02,4.8220e-02,2.5081e-02,5.1431e-02,1.3827e-02,1.0353e-02,3.4038e-02,9.2065e-03,1.6882e-02,2.5085e-02,1.1313e-02,5.2563e-03,6.3894e-03,4.2787e-03,1.8905e-03,1.9196e-03,1.2238e-03,2.2550e-03,1.4770e-03,2.9901e-03,9.5104e-04,3.7957e-04,9.8330e-04,3.5640e-04,4.9029e-04);
const float smsF2[28] = float[](0.0,0.0,784.8088,0.0,1311.686,0.0,0.0,2112.156,2382.364,2652.369,2927.62,0.0,3482.84,3776.067,4049.431,4337.975,4631.133,4926.001,0.0,5527.671,5832.03,6145.928,6462.666,6782.269,0.0,7530.112,0.0,0.0);
const float smsR2[28] = float[](0.0,0.0,0.1608407,0.0,0.8656326,0.0,0.0,0.6407395,0.5358507,0.8359402,0.2685735,0.0,0.2029177,0.2198301,0.8632126,0.2277156,0.5282474,0.349114,0.0,0.6649399,0.3394126,0.531075,0.6452755,0.4588965,0.0,0.3913019,0.0,0.0);
const float smsDP[28] = float[](0.0,0.0,0.7740253,0.0,-0.8150658,0.0,0.0,0.5552454,1.593127,-2.111203,-0.2018282,0.0,-2.046227,-1.102451,1.79069,4.773232,2.506111,2.778775,0.0,1.820138,-2.23061,2.49569,2.372585,-2.381917,0.0,1.596563,0.0,0.0);
const float smsVF[7] = float[](7.228819,7.228819,9.27124,10.31623,11.62496,13.99795,15.28771);
const float smsBLo[7] = float[](20.0,6000.0,8000.0,10000.0,12000.0,14000.0,17000.0);
const float smsBHi[7] = float[](80.0,8000.0,10000.0,12000.0,14000.0,17000.0,21000.0);
const uvec4 smsW0[95] = uvec4[](uvec4(901018791u,1550236787u,2980221071u,1246579032u),uvec4(70761518u,5551695u,127422017u,379864389u),uvec4(917060976u,1670735268u,1651025311u,1617270422u),uvec4(1749561769u,1001050791u,3109698392u,1102434477u),uvec4(3757968165u,4008709170u,3823439139u,3352498727u),uvec4(1320495924u,1805296729u,2862902888u,1768843373u),uvec4(4267547936u,207017424u,3064803414u,1279315356u),uvec4(1897710618u,1042201885u,1243527982u,1445968197u),uvec4(2974329956u,2774118822u,1885315722u,2391961227u),uvec4(3201758602u,925965261u,1253947458u,3409459640u),uvec4(65021385u,14331350u,198755539u,617267148u),uvec4(2963715250u,3063329371u,1703637100u,2491912816u),uvec4(122543314u,3432850879u,1498790463u,2830125251u),uvec4(3821527552u,3923625997u,3822302491u,3469823571u),uvec4(3024468784u,2578296134u,2409208927u,1988782737u),uvec4(3308979735u,3938770141u,1093313586u,1827230688u),uvec4(1557796337u,1272984826u,3034397182u,2997918718u),uvec4(1127790554u,1733584055u,1599246763u,2408871533u),uvec4(3453273171u,1430240337u,1537432253u,2789514030u),uvec4(1291869194u,1292322088u,1141811258u,1075725887u),uvec4(1228620107u,1520258396u,1738169953u,1835634547u),uvec4(406899454u,1840556566u,1599625399u,3099567019u),uvec4(3638697910u,1506290118u,1109997251u,623228621u),uvec4(1302843086u,1381456482u,1482596512u,1802082192u),uvec4(3808841758u,889112241u,3325185957u,565420096u),uvec4(73006019u,573820902u,1614534117u,3335267539u),uvec4(3060545875u,1834461518u,2472961376u,2423549842u),uvec4(3409229890u,2698028110u,1448043444u,2880525624u),uvec4(2570041344u,1102815514u,3234031068u,2839067575u),uvec4(1420137291u,1654099294u,2391569259u,2020767371u),uvec4(183211809u,3325613023u,1874213179u,1227935701u),uvec4(1105003516u,1659371770u,3453159925u,3601474526u),uvec4(3081260963u,1789614498u,2576900510u,1888389488u),uvec4(3653118642u,992856492u,1471761319u,3259940149u),uvec4(1774916608u,1220424469u,3486532389u,3403040842u),uvec4(1618459585u,1548920746u,1801820573u,2324461688u),uvec4(3551319377u,1010450520u,2981409363u,1044725700u),uvec4(300875504u,433711084u,329894123u,540228562u),uvec4(1218622125u,1384422567u,1719832981u,2273474935u),uvec4(265020103u,3393404462u,1620477890u,2662510381u),uvec4(16038177u,801037873u,3366898757u,3081943463u),uvec4(1701424038u,1751606924u,1903521933u,2240185978u),uvec4(4262925857u,551673179u,3241951423u,868009519u),uvec4(349026576u,634996494u,938167630u,3309586115u),uvec4(2639226794u,2690411183u,1902415768u,2257287047u),uvec4(4266977561u,499561149u,3193923408u,1012222399u),uvec4(3383616082u,2747059524u,1269478457u,1572554668u),uvec4(1465688162u,1604280471u,2406248586u,2022213241u),uvec4(12442057u,3660650441u,2493761341u,1219836103u),uvec4(3276584394u,2695210151u,1735239837u,1566927963u),uvec4(1771399017u,1870164847u,1988458615u,2139324281u),uvec4(674365462u,3811107018u,1103709500u,2989280978u),uvec4(652784227u,902447024u,1052194474u,3075422285u),uvec4(3158858575u,2623302248u,2473946732u,2139062143u),uvec4(4277198158u,925743679u,2595574706u,2673776449u),uvec4(549861405u,833830466u,2489661383u,3392257209u),uvec4(1632678229u,2673515680u,1953337965u,2139389831u),uvec4(218162202u,3418703420u,1183869905u,3277501456u),uvec4(3199787271u,2848969241u,1356647213u,1372241232u),uvec4(1605807027u,1704960679u,1972407189u,2239723391u),uvec4(3511037963u,3074272975u,1522770236u,2855028435u),uvec4(1610623763u,1731148838u,2630175817u,1111930577u),uvec4(1364239549u,1667668649u,1903463569u,2038400639u),uvec4(3586847473u,1075922963u,3117724632u,823408401u),uvec4(873796864u,1144271399u,1312110146u,3008320182u),uvec4(2626053800u,2426115479u,2021095034u,2240317317u),uvec4(1780792624u,2479254094u,1683252838u,2795156673u),uvec4(4194193664u,3284487223u,1471725522u,1279167160u),uvec4(1515227048u,1751288219u,2289269899u,2038399871u),uvec4(4263653126u,1002614704u,3343805379u,666322716u),uvec4(854446611u,1004975158u,1054579930u,2931060159u),uvec4(2796118104u,1855355038u,2289728118u,1971292031u),uvec4(3943097342u,1565345587u,3284292294u,622644511u),uvec4(2939137485u,3124737982u,1313103288u,1430938290u),uvec4(1617062556u,2305718160u,2373940095u,2339665267u),uvec4(4272740638u,1329871529u,1588574879u,2655861074u),uvec4(2705042528u,2755239753u,2520746062u,2135588688u),uvec4(2421516910u,2338813037u,2290644872u,2289399671u),uvec4(3173320958u,1143412142u,3217216324u,1094000330u),uvec4(3375479632u,3441999435u,3275404629u,3058150237u),uvec4(2840961382u,2456456818u,2389871479u,2372962934u),uvec4(776536272u,3281954887u,1515809695u,1471715232u),uvec4(1396854684u,942486182u,1043413156u,1229603992u),uvec4(1649958802u,1919643784u,2139062143u,1938065801u),uvec4(2768078819u,2784992497u,2599918825u,1923780587u),uvec4(1416322693u,1399477101u,0u,1582825472u),uvec4(1026708806u,522006059u,303175189u,286396690u),uvec4(336990997u,892342803u,808463148u,589508140u),uvec4(320019224u,303174162u,269422351u,623382547u),uvec4(572597026u,336796186u,303174162u,303174162u),uvec4(269488145u,421269521u,404233756u,286331923u),uvec4(286331153u,286331153u,319951890u,320081937u),uvec4(320017171u,286396946u,286331153u,286331153u),uvec4(303240212u,303174162u,303174163u,303174162u),uvec4(303174162u,303174162u,0u,0u));
uvec4 smsU4(int j){
    return smsW0[j - 0];
}

// one knot = 4 cubic-companded signed bytes (L.re, R.re, L.im, R.im)
vec4 smsDec(uint w)
{
    vec4 b = (vec4(float(w & 255u), float((w >> 8u) & 255u), float((w >> 16u) & 255u), float(w >> 24u)) - 127.0) * 0.007874016;
    return b * b * b;
}
float smsByte(int u4, int bi)
{
    uvec4 w = smsU4(u4 + (bi >> 4));
    return float((w[(bi >> 2) & 3] >> uint(8 * (bi & 3))) & 255u);
}
float smsH01(float j, float sd){ return fract((j + 1.0) * 0.618034 + sd * 0.7548777); }
vec2 smsPol1(vec2 a, vec2 b, float w)                            // (re,im) knots → magnitude-linear, shortest-path phase
{
    float m0 = length(a), m1 = length(b);
    if (m0 < 1e-7 || m1 < 1e-7) return mix(a, b, w);              // atan(0,0) is NaN-land: a zero knot just fades linearly
    float a0 = atan(a.y, a.x), a1 = atan(b.y, b.x);
    float da = a1 - a0; da -= kTau * floor(da / kTau + 0.5);
    float m = mix(m0, m1, w), an = a0 + da * w;
    return m * vec2(cos(an), sin(an));
}
vec4 smsPolar(vec4 c0, vec4 c1, float w)                         // c = (L.re, R.re, L.im, R.im)
{
    vec2 L = smsPol1(vec2(c0.x, c0.z), vec2(c1.x, c1.z), w), R = smsPol1(vec2(c0.y, c0.w), vec2(c1.y, c1.w), w);
    return vec4(L.x, R.x, L.y, R.y);
}
vec2 newPiano(float k, float t, float s, float v, int ZERO)
{
    if (t < 0.0) return vec2(0.0);                              // reverb taps pre-onset
    int z = 0; float bd = 1e9;
    for (int i = ZERO; i < SMS_NZ; i++) { float d = abs(k - smsZ[i].x); if (d < bd) { bd = d; z = i; } }
    vec4 Z = smsZ[z], E = smsZE[z], G = smsZG[z];
    float rate = exp2((k - Z.x) / 12.0);                        // transpose the recorded root
    float te = t * pow(rate, 0.6);                              // higher = a little faster decay
    float u = clamp(log2(1.0 + te * 666.6667) * SMS_KS, 0.0, 11.0);
    int i0 = min(int(u), 10); float fu = u - float(i0);
    // velocity → one-pole cutoff (table fit from the font's own layers, vel 16..112)
    float fz = clamp(v * 7.9375 - 1.0, 0.0, 6.0);
    int vi = min(int(fz), 5);
    float fc = exp2(mix(smsVF[vi], smsVF[vi + 1], fz - float(vi)));
    float ti = floor(t), tf = t - ti;
    int pOff = int(Z.y), nP = int(Z.z);
    vec2 y = vec2(0.0);
    for (int p = ZERO; p < 28; p++) {
        if (p >= nP) break;
        int q = pOff + p;
        float f = smsF[q] * rate;
        if (f > 19500.0) break;
        int wq = 3 * q;                                         // 3 uvec4 = 12 knot words per partial
        uvec4 W0 = smsU4(wq + (i0 >> 2)), W1 = smsU4(wq + ((i0 + 1) >> 2));
        vec4 c0 = smsDec(W0[i0 & 3]), c1 = smsDec(W1[(i0 + 1) & 3]), c;
        if (i0 >= 5) {                                          // sustain knots: POLAR interpolation (measured RMS
            c = smsPolar(c0, c1, fu);                            // magnitudes, held/LS phases) — no mid-knot dips
        } else {
            c = mix(c0, c1, fu);                                 // attack knots: complex-linear (transient-exact)
        }
        c *= smsS[q];
        float x = f / fc, nrm = 1.0 / (1.0 + x * x);           // complex one-pole: c / (1 + j f/fc)
        vec2 cL = vec2(c.x + x * c.z, c.z - x * c.x) * nrm;
        vec2 cR = vec2(c.y + x * c.w, c.w - x * c.y) * nrm;
        float ph = kTau * fract(ti * fract(f) + tf * f);        // float32-safe phase
        float cs = cos(ph), sn = sin(ph);
        float r2 = smsR2[q];
        if (r2 > 0.0) {                                         // measured 2nd string: the pair beats like the recording
            float fb = smsF2[q] * rate;
            float ph2 = kTau * fract(ti * fract(fb) + tf * fb) + smsDP[q];
            cs += r2 * cos(ph2); sn += r2 * sin(ph2);
        }
        y += vec2(cL.x * cs - cL.y * sn, cR.x * cs - cR.y * sn);
    }
    if (te > 6.0) y *= exp2(G.y * (te - 6.0) * 0.16609640474);   // measured tail slope past the last knot
    // residual bands: what the partials did not explain (hammer hash 6-21 kHz, 20-80 Hz thump),
    // NCAR hashed carriers per M and per S set, gains at the same knots
#if SMS_BANDS
    if (G.z > 0.0) {
        int bo = int(Z.w);
        float ub = clamp(log2(1.0 + t * 666.6667) * SMS_KS, 0.0, 11.0);
        int j0 = min(int(ub), 10); float fb = ub - float(j0);
        for (int b = ZERO; b < 7; b++) {
            int bi = (b * 12 + j0) * 2;
            vec2 g0 = vec2(smsByte(bo, bi), smsByte(bo, bi + 1)) * 0.003921569;
            vec2 g1 = vec2(smsByte(bo, bi + 2), smsByte(bo, bi + 3)) * 0.003921569;
            vec2 g = mix(g0 * g0 * g0, g1 * g1 * g1, fb) * G.z;
            if (g.x + g.y < 2e-6) continue;
            float lo = smsBLo[b], hi = smsBHi[b], sd = float(b) * 3.1 + floor(k) * 0.37;
            float sm = 0.0, ss = 0.0;
            for (int j = 0; j < 8; j++) {
                float fj = float(j);
                float fmh = mix(lo, hi, smsH01(fj, sd)), fsh = mix(lo, hi, smsH01(fj, sd + 11.0));
                sm += sin(kTau * (fract(ti * fract(fmh) + tf * fmh) + smsH01(fj, sd + 23.0)));
                ss += sin(kTau * (fract(ti * fract(fsh) + tf * fsh) + smsH01(fj, sd + 37.0)));
            }
            y += vec2(g.x * sm + g.y * ss, g.x * sm - g.y * ss);
        }
    }
#endif
    // the font's own DAHDSR (fluidsynth semantics: linear attack, 96 dB decay/release ramps in dB)
    float a = min(t / max(E.x, 1e-4), 1.0);
    float attDb = min(G.w, 96.0 * max(t - E.x - E.y, 0.0) / max(E.z, 1e-4));
    float relDb = (t > s) ? 96.0 * (t - s) / max(E.w, 1e-3) : 0.0;
    float env = a * exp2(-(attDb + relDb) * 0.16609640474);
    float amp = pow(v * 1.27, SMS_VEL_GAMMA);                   // fluidsynth-measured law, 1 at vel 100
    return y * (G.x * amp * env);
}
vec2 penguinPiano(float k, float t, float s, float v, int ZERO){ return newPiano(k, t, s, v, ZERO); }
vec2 antiResLayer(float k, float t, float s, float v, int ZERO){ return vec2(0.0); }
vec2 pianoStrings(float k, float t, float s, float v, int ZERO){ return newPiano(k, t, s, v, ZERO); }

