/******************************************************************************
 * AKUISISI DATA GEE – PREDIKSI KUALITAS AIR SUNGAI KAPUAS
 * Sentinel-2 SR Harmonized + Cloud Score+ + ERA5-Land (lag & akumulasi)
 *
 * Keluaran (CSV ke Google Drive):
 *   1. MATCHUP_stasiun_<MASK>      : pasangan citra–stasiun per tanggal lintas
 *                                    (data latih model; dipasangkan dengan
 *                                    ONLIMO di Python).
 *   2. KOMPOSIT_stasiun_<MASK>     : komposit musiman di 17 stasiun + estimasi
 *                                    lebar (validasi tingkat komposit & lebar).
 *   3. A_perscene_<TAHUN>          : reflektansi + meteo per citra cerah di
 *                                    1.754 titik (Opsi A: prediksi-lalu-agregasi).
 *   4. B_komposit_semua_musim      : komposit median musiman + meteo musiman +
 *                                    lebar sungai di 1.754 titik (Opsi B).
 *   Total 8 task per run. Setiap kolom spektral punya dua versi:
 *   tererosi (B2, B3, ...) dan tanpa erosi (B2_ne, B3_ne, ...).
 *
 * Fitur turunan (rasio, indeks, turunan spektral orde 1/2, sin/cos bulan) dan
 * lag yang lebih rinci DIHITUNG DI PYTHON agar beban GEE ringan.
 ******************************************************************************/

// =============================== KONFIGURASI ================================
// Aset titik interpolasi: unggah 'kapuas_points_gee.csv' sebagai Table asset
// (Assets -> New -> CSV file; X = longitude, Y = latitude), lalu GANTI path di bawah
// dengan path aset Anda sendiri (lihat tab Assets -> klik aset -> salin "Table ID").
var POINTS_ASSET = 'projects/ID-PROYEK-GEE-ANDA/assets/Kapuas_points_gee';
var EXPORT_FOLDER = 'GEE_Kapuas_claude';
// Kolom ID titik yang ikut diekspor. Jika memakai CSV asli
// (point_id;longitude;latitude), ganti menjadi ['point_id'].
var POINT_ID_COLS = ['point_id', 'segment', 'chain_km'];

// Periode pasangan data (mengikuti cakupan ONLIMO)
var MATCH_START = '2022-09-01';
var MATCH_END   = '2026-04-22';   // eksklusif

// Metode masker awan: 'CSPLUS' (utama) atau 'SCL' (Sen2Cor, uji sensitivitas)
var MASK_METHOD = 'CSPLUS';
var CS_BAND = 'cs_cdf';           // 'cs' atau 'cs_cdf'
var CS_THR  = 0.60;               // 0,50–0,65 umum dipakai; uji 0,50/0,60/0,65

// Masker air
var MNDWI_THR   = 0.0;            // MNDWI(B3,B11) > ambang = air
var USE_GSW     = true;           // batasi ke JRC GSW max_extent (+dilatasi)
var GSW_DILATE  = 60;             // m; toleransi migrasi alur
var ERODE_M     = 10;             // m; erosi tepi. Versi TANPA erosi (akhiran _ne)
                                  // selalu ikut dihitung dalam run yang sama, jadi
                                  // pemilihan per kelas lebar dilakukan di Python.

// Buffer ekstraksi
var BUF_STATION = 300;            // m, sekitar stasiun
var BUF_POINT   = 250;            // m, titik interpolasi (jarak antartitik 1 km)
var R_WIDTH     = 1000;           // m, radius estimasi lebar sungai
var MIN_PIX     = 5;              // jumlah piksel air murni & cerah minimum

// Filter scene longgar: masker dilakukan per piksel, jadi scene berawan
// tetap dipakai bila alur sungainya cerah.
var MAX_SCENE_CLOUD = 95;

// Ekspor titik interpolasi? (false saat run uji SCL: cukup matchup stasiun)
var RUN_POINTS = true;
var YEARS_A = [2022, 2023, 2024, 2025, 2026];   // Opsi A: 1 task per tahun

// Definisi musim (silakan sesuaikan dengan klimatologi ERA5/CHIRPS Kapuas)
// HUJAN: Okt(Y)–Mar(Y+1); TRANSISI: Apr–Mei; KEMARAU: Jun–Sep
var SEASONS = [{name: 'HUJAN_2021_2022', start: '2022-01-01', end: '2022-04-01'}];
for (var y = 2022; y <= 2026; y++) {
  SEASONS.push({name: 'TRANSISI_' + y, start: y + '-04-01', end: y + '-06-01'});
  SEASONS.push({name: 'KEMARAU_'  + y, start: y + '-06-01', end: y + '-10-01'});
  if (y < 2026) {
    SEASONS.push({name: 'HUJAN_' + y + '_' + (y + 1),
                  start: y + '-10-01', end: (y + 1) + '-04-01'});
  }
}

// ============================== DATA DASAR ==================================
var STATIONS_RAW = [
  ['KLHK150', 109.339986, -0.019620, 325], ['KLHK40', 109.354457, -0.040781, 213],
  ['KLHK329', 109.364885, -0.019714, 182], ['KLHK154', 109.393222, -0.083212, 234],
  ['KLHK322', 109.417991, -0.144407, 204], ['KLHK323', 109.942857,  0.426221,  45],
  ['KLHK155', 110.615646,  0.114829, 822], ['KLHK327', 110.758639, -0.426691,  25],
  ['KLHK151', 110.796194, -0.001765, 539], ['KLHK328', 110.877741, -0.131052,  57],
  ['KLHK152', 111.491656,  0.079769, 263], ['KLHK153', 111.519426,  0.059043, 371],
  ['KLHK324', 111.736168, -0.337747, 128], ['KLHK149', 111.792788,  0.340810, 258],
  ['KLHK318', 111.965281,  0.526945, 381], ['KLHK347', 112.279357,  0.665538, 272],
  ['KLHK346', 113.041035,  0.802289, 142]
];
var stations = ee.FeatureCollection(STATIONS_RAW.map(function (r) {
  return ee.Feature(ee.Geometry.Point([r[1], r[2]]), {STASIUN: r[0], lebar_m: r[3]});
}));
// Geometri titik dibangun ulang dari kolom longitude/latitude, sehingga tetap
// benar walaupun asset diunggah tanpa pengaturan kolom X/Y (geometri kosong).
// Ubah nama kolom bila di asset Anda berbeda (mis. 'Long'/'Lat').
var LON_COL = 'longitude';
var LAT_COL = 'latitude';
// Asset dari SHAPEFILE (geometri sudah ada): set USE_ASSET_GEOMETRY = true dan
// sesuaikan ID_COL dengan nama kolom ID titik di shapefile (bernilai 1–1754,
// urutan sama dengan kapuas_points_gee.csv agar segment/chain_km tersambung di tahap 3).
var USE_ASSET_GEOMETRY = false;
var ID_COL = 'point_id';
var points = ee.FeatureCollection(POINTS_ASSET).map(function (f) {
  f = f.set('point_id', f.get(ID_COL));
  return USE_ASSET_GEOMETRY ? f :
    f.setGeometry(ee.Geometry.Point([f.getNumber(LON_COL), f.getNumber(LAT_COL)]));
});

var stationsBuf = stations.map(function (f) { return f.buffer(BUF_STATION); });
var pointsBuf   = points.map(function (f) { return f.buffer(BUF_POINT); });

var AOI = points.geometry().bounds().buffer(5000).union(stations.geometry().buffer(5000)).bounds();

var S2_BANDS = ['B1','B2','B3','B4','B5','B6','B7','B8','B8A','B9','B11','B12'];
var SPEC    = S2_BANDS.concat(['MNDWI']);
var SPEC_NE = SPEC.map(function (b) { return b + '_ne'; });
var csPlus = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED');
var ERA5 = ee.ImageCollection('ECMWF/ERA5_LAND/DAILY_AGGR');
var ERA5_PROJ = ERA5.first().projection();

var gsw = ee.Image('JRC/GSW1_4/GlobalSurfaceWater').select('max_extent').unmask(0)
  .focalMax(GSW_DILATE, 'circle', 'meters').gt(0);

function s2Collection(start, end) {
  return ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterBounds(AOI)
    .filterDate(start, end)
    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', MAX_SCENE_CLOUD))
    .linkCollection(csPlus, [CS_BAND]);
}

// ========================== PRA-PROSES PER CITRA ============================
function prep(img) {
  var refl = img.select(S2_BANDS).multiply(0.0001);
  var mndwi = refl.normalizedDifference(['B3', 'B11']).rename('MNDWI');

  // --- Masker awan ---
  var clear;
  if (MASK_METHOD === 'SCL') {
    var scl = img.select('SCL');
    // buang: 0 no data, 1 saturated, 3 cloud shadow, 8/9 cloud, 10 cirrus
    // CATATAN: air gambut sangat gelap bisa terlabel 2 (dark area) atau 3
    // (cloud shadow) -> bandingkan jumlah matchup dengan CSPLUS.
    clear = scl.neq(0).and(scl.neq(1)).and(scl.neq(3))
               .and(scl.neq(8)).and(scl.neq(9)).and(scl.neq(10));
  } else {
    clear = img.select(CS_BAND).gte(CS_THR);
  }

  // --- Masker air (piksel murni) ---
  var water = mndwi.gt(MNDWI_THR);
  if (USE_GSW) { water = water.and(gsw); }
  var pure = (ERODE_M > 0) ? water.focalMin(ERODE_M, 'square', 'meters') : water;

  var valid   = pure.and(clear);    // tererosi (piksel air murni)
  var validNE = water.and(clear);   // tanpa erosi (untuk sungai sempit)

  var spec = refl.addBands(mndwi);
  // ee.Image(...) wajib: copyProperties() mengembalikan ee.Element
  return ee.Image(spec.updateMask(valid)
    .addBands(spec.updateMask(validNE).rename(SPEC_NE))
    .addBands(img.select(CS_BAND).rename('cs'))
    .addBands(valid.rename('valid'))                    // 0/1 untuk hitung piksel
    .addBands(validNE.rename('valid_ne'))
    .addBands(water.updateMask(clear).rename('wocc'))   // okupansi air (musiman)
    .copyProperties(img, ['system:time_start', 'system:index', 'MGRS_TILE',
      'SPACECRAFT_NAME', 'MEAN_SOLAR_ZENITH_ANGLE', 'CLOUDY_PIXEL_PERCENTAGE']));
}

// ======================== METEOROLOGI ERA5-LAND =============================
function era5Day(day) {
  return ee.Image(ERA5.filterDate(day, day.advance(1, 'day')).first());
}
function fillCoast(img) {
  // ERA5-Land hanya daratan; isi piksel kosong dekat pantai/muara
  var filled = img.reproject(ERA5_PROJ).focalMean(2, 'square', 'pixels');
  return img.unmask(filled);
}

// Fitur meteorologi untuk satu tanggal lintas (hari UTC; lintas S2 ~03.30 UTC
// = 10.30 WIB, tanggal sama). P_lag0 = total hari itu (termasuk jam setelah
// lintas) -> uji juga model tanpa P_lag0.
function meteoForDate(date) {
  var d0 = ee.Date(ee.Date(date).format('YYYY-MM-dd'));
  var out = ee.Image([]);
  for (var l = 0; l <= 7; l++) {
    out = out.addBands(era5Day(d0.advance(-l, 'day'))
      .select('total_precipitation_sum').multiply(1000).rename('P_lag' + l));   // mm
  }
  [3, 7, 14, 30].forEach(function (n) {
    out = out.addBands(ERA5.filterDate(d0.advance(-(n - 1), 'day'), d0.advance(1, 'day'))
      .select('total_precipitation_sum').sum().multiply(1000).rename('P_acc' + n));
  });
  var e0 = era5Day(d0);
  var last7 = ERA5.filterDate(d0.advance(-6, 'day'), d0.advance(1, 'day'));
  out = out.addBands(ee.Image([
    e0.select('temperature_2m').subtract(273.15).rename('T2m'),
    last7.select('temperature_2m').mean().subtract(273.15).rename('T2m_mean7'),
    e0.select('surface_solar_radiation_downwards_sum').divide(1e6).rename('SSRD_MJ'),
    e0.select('u_component_of_wind_10m').hypot(e0.select('v_component_of_wind_10m')).rename('WS10'),
    e0.select('total_evaporation_sum').multiply(-1000).rename('EVAP_mm'),
    last7.select('runoff_sum').sum().multiply(1000).rename('RO_acc7'),
    e0.select('volumetric_soil_water_layer_1').rename('SM1')
  ]));
  return fillCoast(out);
}
var MET_BANDS = ['P_lag0','P_lag1','P_lag2','P_lag3','P_lag4','P_lag5','P_lag6','P_lag7',
  'P_acc3','P_acc7','P_acc14','P_acc30','T2m','T2m_mean7','SSRD_MJ','WS10','EVAP_mm','RO_acc7','SM1'];

// ===================== EKSTRAKSI PER CITRA (MATCHUP / OPSI A) ===============
function extractScene(img, fc) {
  var p = ee.Image(prep(img));
  var x = p.select(SPEC.concat(SPEC_NE).concat(['cs'])).addBands(meteoForDate(img.date()));
  var sub = fc.filterBounds(img.geometry());
  var r1 = x.reduceRegions({collection: sub, reducer: ee.Reducer.median(),
                            scale: 10, tileScale: 4});
  var r2 = p.select(['valid', 'valid_ne']).reduceRegions({collection: r1,
            reducer: ee.Reducer.sum(), scale: 10, tileScale: 4});
  r2 = r2.map(function (f) {
    return f.set({n_pix: f.get('valid'), n_pix_ne: f.get('valid_ne')});
  });
  return r2.map(function (f) {
    return f.set({
      date: img.date().format('YYYY-MM-dd', 'Asia/Jakarta'),
      time_utc: img.date().format('HH:mm'),
      tile: img.get('MGRS_TILE'),
      sensor: img.get('SPACECRAFT_NAME'),
      sza: img.get('MEAN_SOLAR_ZENITH_ANGLE'),
      scene_cloud: img.get('CLOUDY_PIXEL_PERCENTAGE'),
      img_id: img.get('system:index'),
      mask: MASK_METHOD
    }).setGeometry(null);
  });
}

function perScene(fc, start, end) {
  return s2Collection(start, end)
    .map(function (img) { return extractScene(img, fc); })
    .flatten()
    .filter(ee.Filter.or(ee.Filter.gte('n_pix', MIN_PIX), ee.Filter.gte('n_pix_ne', MIN_PIX)));
}

// =================== KOMPOSIT MUSIMAN + LEBAR (OPSI B) ======================
function seasonal(fc, season) {
  var col = s2Collection(season.start, season.end).map(prep);
  var comp = col.select(SPEC.concat(SPEC_NE)).median();
  var nobs = col.select(['valid', 'valid_ne']).sum().rename(['n_obs', 'n_obs_ne']);
  var occ  = col.select('wocc').mean();                             // frekuensi air
  var waterSeason = occ.gte(0.5);

  var era = ERA5.filterDate(season.start, season.end);
  var metS = fillCoast(ee.Image([
    era.select('total_precipitation_sum').mean().multiply(1000).rename('P_mean_mmday'),
    era.select('total_precipitation_sum').sum().multiply(1000).rename('P_total_mm'),
    era.select('temperature_2m').mean().subtract(273.15).rename('T2m_mean'),
    era.select('surface_solar_radiation_downwards_sum').mean().divide(1e6).rename('SSRD_MJ_mean'),
    era.select('runoff_sum').sum().multiply(1000).rename('RO_total_mm'),
    era.select('volumetric_soil_water_layer_1').mean().rename('SM1_mean')
  ]));

  var r1 = comp.addBands(metS).reduceRegions({collection: fc, reducer: ee.Reducer.median(),
            scale: 10, tileScale: 4});
  var r2 = nobs.reduceRegions({collection: r1, reducer: ee.Reducer.median(),
            scale: 10, tileScale: 4});
  // Lebar: luas air musiman dalam lingkaran R_WIDTH / (2*R_WIDTH) (aproksimasi;
  // koreksi geometri lingkaran & validasi dengan lebar lapangan di Python)
  var area = ee.Image.pixelArea().updateMask(waterSeason).rename('water_area_m2');
  var r3 = area.reduceRegions({
    collection: r2.map(function (f) { return f.setGeometry(f.geometry().centroid(1).buffer(R_WIDTH)); }),
    reducer: ee.Reducer.sum().setOutputs(['water_area_m2']), scale: 10, tileScale: 4});
  return r3.map(function (f) {
    return f.set({season: season.name, width_est_m: ee.Number(f.get('water_area_m2')).divide(2 * R_WIDTH),
                  n_scene: col.size(), mask: MASK_METHOD}).setGeometry(null);
  });
}

// ================================ EKSPOR =====================================
var SCENE_COLS = SPEC.concat(SPEC_NE).concat(['cs', 'n_pix', 'n_pix_ne']).concat(MET_BANDS)
  .concat(['date', 'time_utc', 'tile', 'sensor', 'sza', 'scene_cloud', 'img_id', 'mask']);
var COMP_COLS = SPEC.concat(SPEC_NE).concat(['n_obs', 'n_obs_ne', 'P_mean_mmday', 'P_total_mm',
  'T2m_mean', 'SSRD_MJ_mean', 'RO_total_mm', 'SM1_mean', 'water_area_m2', 'width_est_m',
  'n_scene', 'season', 'mask']);

// 1) Matchup stasiun (data latih)
Export.table.toDrive({
  collection: perScene(stationsBuf, MATCH_START, MATCH_END),
  description: 'MATCHUP_stasiun_' + MASK_METHOD, folder: EXPORT_FOLDER, fileFormat: 'CSV',
  selectors: ['STASIUN', 'lebar_m'].concat(SCENE_COLS)
});

// 2) Komposit musiman di stasiun (validasi tingkat komposit & lebar)
Export.table.toDrive({
  collection: ee.FeatureCollection(SEASONS.map(function (s) { return seasonal(stationsBuf, s); })).flatten(),
  description: 'KOMPOSIT_stasiun_' + MASK_METHOD, folder: EXPORT_FOLDER, fileFormat: 'CSV',
  selectors: ['STASIUN', 'lebar_m'].concat(COMP_COLS)
});

// 3) Opsi A – per citra di titik interpolasi: 1 task per tahun kalender
//    (musim ditetapkan dari kolom 'date' di Python)
// 4) Opsi B – komposit semua musim dalam 1 task
if (RUN_POINTS) {
  YEARS_A.forEach(function (yr) {
    var st = (yr === 2022) ? '2022-01-01' : yr + '-01-01';
    var en = (yr === 2026) ? '2026-10-01' : (yr + 1) + '-01-01';
    Export.table.toDrive({
      collection: perScene(pointsBuf, st, en),
      description: 'A_perscene_' + yr + '_' + MASK_METHOD, folder: EXPORT_FOLDER, fileFormat: 'CSV',
      selectors: POINT_ID_COLS.concat(SCENE_COLS)
    });
  });
  Export.table.toDrive({
    collection: ee.FeatureCollection(SEASONS.map(function (s) { return seasonal(pointsBuf, s); })).flatten(),
    description: 'B_komposit_semua_musim_' + MASK_METHOD, folder: EXPORT_FOLDER, fileFormat: 'CSV',
    selectors: POINT_ID_COLS.concat(COMP_COLS)
  });
}

// ============================ PEMERIKSAAN VISUAL =============================
var demo = s2Collection('2024-06-01', '2024-10-01').map(prep);
Map.centerObject(stations, 8);
Map.addLayer(demo.select(['B4', 'B3', 'B2']).median(), {min: 0, max: 0.08}, 'Air cerah KEMARAU 2024 (RGB)');
Map.addLayer(demo.select('valid').sum().selfMask(), {min: 1, max: 30, palette: ['red', 'yellow', 'green']},
             'Jumlah obs. cerah/piksel KEMARAU 2024');
Map.addLayer(stationsBuf, {color: 'cyan'}, 'Buffer stasiun');
Map.addLayer(points, {color: 'white'}, 'Titik interpolasi');
// ---- PEMERIKSAAN ASSET TITIK (wajib cek sebelum menekan Run pada task) ----
print('Jumlah titik interpolasi (harus 1754):', points.size());
print('Contoh titik (cek kolom & koordinat):', points.first());
print('Batas titik (harus ~lon 109–114, lat -0.5–1):', points.geometry().bounds());
print('Contoh hasil Opsi A (harus ada baris):',
      perScene(pointsBuf, '2024-06-01', '2024-10-01').limit(5));
print('Jumlah scene S2 periode matchup:', s2Collection(MATCH_START, MATCH_END).size());
print('Contoh matchup (10 baris):', perScene(stationsBuf, '2024-06-01', '2024-10-01').limit(10));