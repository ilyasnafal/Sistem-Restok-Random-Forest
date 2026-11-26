import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_percentage_error
from sklearn.model_selection import train_test_split
import datetime
import re
import os

# Mengatur tampilan halaman menjadi mode lebar
st.set_page_config(page_title="Sistem Restock ML", layout="wide")

# ==============================================================================
# CSS KUSTOM UNTUK UI (TOMBOL LOGOUT UKURAN TETAP & DI TENGAH)
# ==============================================================================
st.markdown("""
    <style>
    /* Desain khusus untuk tombol Logout (Tipe Primary) */
    .stButton > button[kind="primary"] {
        background-color: transparent !important;
        color: #ff4c4c !important;
        border: 1px solid rgba(255, 76, 76, 0.5) !important;
        max-width: 150px !important;      /* Kunci ukuran maksimal agar tidak melar saat sidebar ditutup */
        margin: 0 auto !important;        /* Kunci posisi agar selalu persis di tengah kolom */
        display: block !important;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #ff4c4c !important;
        color: white !important;
        border-color: #ff4c4c !important;
        transition: all 0.2s ease-in-out;
    }
    </style>
""", unsafe_allow_html=True)

# ==============================================================================
# 1. INISIALISASI SESSION STATE & SISTEM AUTO-SAVE DATABASE
# ==============================================================================
if 'logged_in' not in st.session_state:
    st.session_state['logged_in'] = False
    st.session_state['role'] = None

if 'df_master' not in st.session_state:
    if os.path.exists('master_stok_terkini.csv'):
        st.session_state['df_master'] = pd.read_csv('master_stok_terkini.csv')
        st.session_state['last_uploaded'] = 'Database Tersimpan (master_stok_terkini.csv)'
    else:
        st.session_state['df_master'] = pd.DataFrame({
            'Nama Barang': ['Gelas Emas', 'Gelas Emas', 'Gelas Emas', 'Kindy Bag', 'Kindy Bag', 'Kindy Bag'],
            'Keuntungan': [3000, 3500, 3200, 11000, 12000, 11500],
            'Pendapatan': [6000, 7000, 6500, 50000, 55000, 52000],
            'Total':      [2, 3, 2, 1, 2, 1]
        })
        st.session_state['last_uploaded'] = None

if 'riwayat_forecast' not in st.session_state:
    st.session_state['riwayat_forecast'] = pd.DataFrame(columns=[
        'Waktu Peramalan', 'Nama Produk', 'Metode', 'Rekomendasi Kuantitas', 'Estimasi Waktu', 'Reorder Point (ROP)'
    ])

# ==============================================================================
# 2. HALAMAN LOGIN
# ==============================================================================
if not st.session_state['logged_in']:
    st.markdown("<h2 style='text-align: center;'>🔑 Login Sistem Peramalan Restock</h2>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        with st.form("login_form"):
            input_user = st.text_input("Username")
            input_pass = st.text_input("Password", type="password")
            submit_button = st.form_submit_button("Masuk ke Sistem")
            
            if submit_button:
                try:
                    if input_user == st.secrets["data_admin"]["username"] and input_pass == st.secrets["data_admin"]["password"]:
                        st.session_state['logged_in'] = True
                        st.session_state['role'] = "Admin"
                        st.rerun()
                    elif input_user == st.secrets["data_owner"]["username"] and input_pass == st.secrets["data_owner"]["password"]:
                        st.session_state['logged_in'] = True
                        st.session_state['role'] = "Owner"
                        st.rerun()
                    else:
                        st.error("Username atau Password Salah!")
                except KeyError:
                    if input_user == "admin123" and input_pass == "admin":
                        st.session_state['logged_in'] = True
                        st.session_state['role'] = "Admin"
                        st.rerun()
                    elif input_user == "owner123" and input_pass == "owner":
                        st.session_state['logged_in'] = True
                        st.session_state['role'] = "Owner"
                        st.rerun()
                    else:
                        st.error("Data kredensial tidak valid!")

# ==============================================================================
# 3. HALAMAN UTAMA APLIKASI
# ==============================================================================
else:
    role_user = st.session_state['role']

    # --------------------------------------------------------------------------
    # HEADER UTAMA & LOGOUT (DIPOSISIKAN TERPUSAT DI KOLOM KANAN)
    # --------------------------------------------------------------------------
    col_judul, col_logout = st.columns([4.5, 1.2]) 
    
    with col_judul:
        st.title("Sistem Informasi Optimalisasi Restock berbasis Machine Learning")
        
    with col_logout:
        icon_role = "👑 Owner" if role_user == "Owner" else "👨‍💻 Admin"
        
        # Format text-align 'center' agar tulisan status tepat berada di atas tengah tombol
        st.markdown(f"<div style='text-align: center; padding-bottom: 5px; font-size: 1.1em;'>Status: <b>{icon_role}</b></div>", unsafe_allow_html=True)
        
        if st.button("Keluar (Logout)", use_container_width=True, type="primary"):
            st.session_state['logged_in'] = False
            st.session_state['role'] = None
            st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)

    # --------------------------------------------------------------------------
    # SIDEBAR & PENGATURAN DATA
    # --------------------------------------------------------------------------
    st.sidebar.title("📂 Pengaturan Data")
        
    uploaded_file = st.sidebar.file_uploader("Timpa Master Stok dengan File", type=["xlsx", "xls", "csv"])
    
    if uploaded_file is not None and uploaded_file.name != st.session_state['last_uploaded']:
        try:
            if uploaded_file.name.endswith(('.xlsx', '.xls')):
                df_temp = pd.read_excel(uploaded_file, header=None)
                header_idx = 0
                for i, row in df_temp.iterrows():
                    if any(isinstance(item, str) and ('nama' in item.lower() or 'produk' in item.lower() or 'item' in item.lower() or 'name' in item.lower()) for item in row):
                        header_idx = i
                        break
                df_temp = pd.read_excel(uploaded_file, header=header_idx)
            else:
                df_temp = pd.read_csv(uploaded_file)
                
            df_temp.columns = [str(c).strip() for c in df_temp.columns]
            
            col_nama = next((c for c in df_temp.columns if 'nama' in c.lower() or 'produk' in c.lower() or 'item' in c.lower() or 'name' in c.lower()), None)
            col_total = next((c for c in df_temp.columns if 'total' in c.lower() or 'jumlah' in c.lower() or 'qty' in c.lower()), None)
            col_pendapatan = next((c for c in df_temp.columns if 'pendapatan' in c.lower() or 'revenue' in c.lower() or 'omset' in c.lower()), None)
            col_keuntungan = next((c for c in df_temp.columns if 'keuntungan' in c.lower() or 'profit' in c.lower() or 'laba' in c.lower()), None)

            if None in [col_nama, col_total, col_pendapatan, col_keuntungan]:
                st.sidebar.error("⚠️ Format kolom tidak dikenali! File Excel Anda setidaknya harus memiliki variasi kolom untuk: Nama/Produk/Name, Total/Jumlah/Qty, Pendapatan/Omset, dan Keuntungan/Laba.")
            else:
                df_temp = df_temp.rename(columns={
                    col_nama: 'Nama Barang', col_total: 'Total',
                    col_pendapatan: 'Pendapatan', col_keuntungan: 'Keuntungan'
                })
                
                def bersihkan_angka(x):
                    if pd.isna(x): return 0
                    if isinstance(x, (int, float)): return int(x)
                    x = str(x).lower().replace('rp', '').strip()
                    if ',' in x: x = x.split(',')[0]
                    x = x.replace('.', '')
                    x = re.sub(r'[^0-9]', '', x)
                    return int(x) if x else 0

                for col in ['Keuntungan', 'Pendapatan', 'Total']:
                    df_temp[col] = df_temp[col].apply(bersihkan_angka)
                    
                df_temp = df_temp.dropna(subset=['Total', 'Nama Barang'])
                
                st.session_state['df_master'] = df_temp
                st.session_state['last_uploaded'] = uploaded_file.name
                
                df_temp.to_csv('master_stok_terkini.csv', index=False)
                
                st.sidebar.success("✅ File berhasil diproses dan disimpan ke memori permanen!")
            
        except Exception as e:
            st.sidebar.error(f"Gagal memproses file: {e}. Terjadi kesalahan saat membaca dokumen.")

    # PANDUAN SISTEM DI SIDEBAR
    st.sidebar.markdown("---")
    st.sidebar.title("📖 Panduan Sistem")
    with st.sidebar.expander("Klik untuk membaca Peran & Wewenang"):
        st.markdown("""
        **1. Hak Akses Admin**
        _Fokus pada manajemen kelengkapan data._
        * **Master Stok:** Memantau dan mengunduh rekapan data penjualan terbaru.
        * **Input Data Baru:** Menambahkan produk baru atau memperbarui data penjualan secara manual tanpa perlu Excel.
        * **Upload File:** Mengganti seluruh struktur database secara massal menggunakan file Excel/CSV.
        * _(Catatan: Admin tidak memiliki akses ke fitur Peramalan dan Laporan Keuangan)._
        
        ---
        
        **2. Hak Akses Owner**
        _Fokus pada analisis dan keputusan strategis._
        * **Dashboard:** Memantau kinerja ringkas toko.
        * **Forecasting & ROP:** Memanfaatkan *Machine Learning* untuk memprediksi target restock bulan depan, menghitung kapan harus melakukan pemesanan ulang (Reorder Point), dan mengetahui kapan stok akan habis.
        * **Keuangan:** Menganalisis total omset, modal (HPP), dan melacak produk mana yang memberikan *Margin Profit (%)* terbesar.
        * _(Catatan: Owner tidak perlu melakukan input ketik data secara manual)._
        """)

    # MEMORI AKTIF DI PALING BAWAH
    st.sidebar.markdown("---")
    if st.session_state['last_uploaded']:
        st.sidebar.info(f"💾 **Memori Aktif:**\n{st.session_state['last_uploaded']}")
    else:
        st.sidebar.info("💾 **Memori Aktif:**\nData Bawaan (Dummy)")

    df_clean = st.session_state['df_master']

    # --------------------------------------------------------------------------
    # KONTEN UTAMA: TABS
    # --------------------------------------------------------------------------
    if role_user == "Owner":
        tabs = st.tabs(["🏠 Dashboard", "🔮 Forecasting & ROP", "📦 Master Stok", "💰 Keuangan"])
        tab_dash, tab_forecast, tab_stok, tab_keu = tabs
    else:
        tabs = st.tabs(["🏠 Dashboard", "📦 Master Stok", "➕ Input Data Baru"])
        tab_dash, tab_stok, tab_input = tabs

    # ==========================================================================
    # TAB DASHBOARD
    # ==========================================================================
    with tab_dash:
        st.header("Kinerja Ringkas Toko")
        total_sku = len(df_clean['Nama Barang'].unique())
        total_terjual = int(df_clean['Total'].sum())
        total_keuntungan = int(df_clean['Keuntungan'].sum())
        
        col1, col2, col3 = st.columns(3)
        col1.metric("Total SKU Produk", f"{total_sku} Item")
        col2.metric("Total Produk Terjual", f"{total_terjual} Unit")
        col3.metric("Total Keuntungan", f"Rp {total_keuntungan:,.0f}")
        
        st.markdown("---")
        st.subheader("📊 Tren Volume Transaksi Keseluruhan")
        st.line_chart(df_clean[['Total']].copy())

    # ==========================================================================
    # TAB FORECASTING (OWNER)
    # ==========================================================================
    if role_user == "Owner":
        with tab_forecast:
            st.header("🔮 Peramalan Kuantitas & Reorder Point")
            st.markdown("<br>", unsafe_allow_html=True)
            col_form, col_hasil = st.columns([1, 1.2])
            
            with col_form:
                with st.container(border=True):
                    with st.form("owner_forecast_form", border=False):
                        
                        metode_pilihan = st.radio(
                            "Pilih Metode Peramalan:", 
                            ["Random Forest Regressor", "Regresi Linier", "Keduanya"],
                            horizontal=False,
                            help="💡 Random Forest: Menggunakan banyak perkiraan dari pola data sebelumnya, lalu menggabungkannya menjadi satu prediksi. Cocok untuk penjualan yang naik-turun atau tidak menentu.\n\n💡 Regresi Linier: Melihat kecenderungan penjualan dari waktu ke waktu untuk memperkirakan nilai berikutnya. Cocok untuk penjualan yang memiliki tren naik atau turun yang relatif teratur."
                        )
                        
                        st.markdown("<br>", unsafe_allow_html=True)
                        
                        daftar_produk = df_clean['Nama Barang'].unique().tolist()
                        produk_pilihan = st.selectbox("Pilih Produk yang Ingin Diprediksi:", daftar_produk)
                        
                        st.markdown("<hr>", unsafe_allow_html=True)
                        st.markdown("**Pengaturan Reorder Point (ROP) & Estimasi Waktu**")
                        
                        stok_saat_ini = st.number_input(
                            "📦 Sisa Stok di Gudang Saat Ini (Unit):", 
                            min_value=0, value=0, step=1,
                            help="Masukkan jumlah fisik barang yang tersisa di gudang saat ini. Digunakan untuk memprediksi kapan Anda harus memesan lagi."
                        )
                        
                        col_rop1, col_rop2 = st.columns(2)
                        with col_rop1:
                            lead_time = st.number_input(
                                "⏳ Lead Time (Hari):", 
                                min_value=0, value=3, step=1,
                                help="Waktu Tunggu: Berapa lama waktu yang dibutuhkan sejak Anda memesan barang hingga tiba di gudang."
                            )
                        with col_rop2:
                            safety_stock = st.number_input(
                                "🛡️ Safety Stock (Unit):", 
                                min_value=0, value=2, step=1,
                                help="Stok Aman: Jumlah stok cadangan ekstra untuk berjaga-jaga jika pengiriman telat atau permintaan melonjak mendadak."
                            )
                        
                        st.markdown("<br>", unsafe_allow_html=True)
                        submit_owner = st.form_submit_button("Lakukan Peramalan")
                        
            with col_hasil:
                st.markdown("### Hasil Analisis & Keputusan")
                if submit_owner:
                    item_df = df_clean[df_clean['Nama Barang'] == produk_pilihan].copy()
                    
                    if len(item_df) >= 3:
                        X_item = item_df[['Keuntungan', 'Pendapatan']]
                        y_item = item_df['Total']
                        
                        X_train, X_test, y_train, y_test = train_test_split(X_item, y_item, test_size=0.2, random_state=42)
                        input_pred = pd.DataFrame([[item_df['Keuntungan'].mean(), item_df['Pendapatan'].mean()]], columns=['Keuntungan', 'Pendapatan'])
                        
                        waktu_sekarang = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                        def latih_dan_tampilkan(nama_model, model_obj):
                            model_obj.fit(X_train, y_train)
                            y_pred_test = model_obj.predict(X_test)
                            mape_val = mean_absolute_percentage_error(y_test, y_pred_test)
                            
                            next_pred = model_obj.predict(input_pred)[0]
                            pred_riil = max(0, round(next_pred))
                            
                            bulan_indo = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus", "September", "Oktober", "November", "Desember"]
                            bulan_sekarang = datetime.date.today().month
                            tahun_sekarang = datetime.date.today().year
                            
                            if pred_riil > 0:
                                sisa_bulan = stok_saat_ini / pred_riil
                                tambahan_bulan = int(sisa_bulan)
                                
                                bulan_target_num = bulan_sekarang + tambahan_bulan
                                tahun_target = tahun_sekarang + ((bulan_target_num - 1) // 12)
                                bulan_indeks = (bulan_target_num - 1) % 12
                                
                                nama_bulan_target = bulan_indo[bulan_indeks]
                                waktu_restock = f"Bulan {nama_bulan_target} {tahun_target}"
                            else:
                                waktu_restock = "Belum Perlu (Prediksi Penjualan 0)"
                            
                            penjualan_harian = pred_riil / 30
                            rop_val = int(round((penjualan_harian * lead_time) + safety_stock))
                            
                            if stok_saat_ini <= rop_val:
                                status_rop = f"🚨 STOK KRITIS! (Sisa {stok_saat_ini} ≤ ROP {rop_val})"
                                st.error(f"**STATUS ROP:** {status_rop} - Segera lakukan pesanan!")
                            else:
                                status_rop = f"✅ AMAN (Sisa {stok_saat_ini} > ROP {rop_val})"
                                st.success(f"**STATUS ROP:** {status_rop}")
                            
                            label_rop_tabel = str(rop_val)
                            
                            st.info(f"💡 Rekomendasi Kuantitas Restock ({nama_model}): **{pred_riil} unit**")
                            st.warning(f"⏳ Perkiraan Harus Restock: **{waktu_restock}**")
                            st.markdown(f"📈 Akurasi Galat (MAPE): **{mape_val*100:.2f}%**")
                            st.markdown("<hr>", unsafe_allow_html=True)
                            
                            riwayat_baru = pd.DataFrame([{
                                'Waktu Peramalan': waktu_sekarang, 
                                'Nama Produk': produk_pilihan, 
                                'Metode': nama_model, 
                                'Rekomendasi Kuantitas': f"{pred_riil} unit",
                                'Estimasi Waktu': waktu_restock,
                                'Reorder Point (ROP)': label_rop_tabel
                            }])
                            st.session_state['riwayat_forecast'] = pd.concat([st.session_state['riwayat_forecast'], riwayat_baru], ignore_index=True)

                        if metode_pilihan in ["Random Forest Regressor", "Keduanya"]:
                            latih_dan_tampilkan("Random Forest", RandomForestRegressor(n_estimators=100, random_state=42))
                            
                        if metode_pilihan in ["Regresi Linier", "Keduanya"]:
                            latih_dan_tampilkan("Regresi Linier", LinearRegression())
                            
                    else:
                        st.error(f"⚠️ Riwayat data historis '{produk_pilihan}' kurang dari 3 baris ({len(item_df)} baris). Tidak dapat melakukan peramalan.")
                else:
                    st.write("Silakan isi form di sebelah kiri, lalu klik 'Lakukan Peramalan'.")

            st.markdown("<br><hr><br>", unsafe_allow_html=True)
            st.header("📋 Tabel Riwayat Hasil Peramalan Otomatis (Log Sistem)")
            if st.session_state['riwayat_forecast'].empty:
                st.info("Belum ada riwayat peramalan yang dicatat.")
            else:
                st.dataframe(st.session_state['riwayat_forecast'], use_container_width=True)

        # ==========================================================================
        # TAB KEUANGAN
        # ==========================================================================
        with tab_keu:
            st.header("Laporan Keuangan & Profitabilitas")
            st.write("Menampilkan rekapitulasi finansial, perbandingan modal vs keuntungan, dan margin profit toko.")
            
            if df_clean.empty:
                st.warning("Data Master Stok masih kosong.")
            else:
                st.markdown("<br>", unsafe_allow_html=True)
                
                daftar_filter = ["Keseluruhan (Semua Produk)"] + list(df_clean['Nama Barang'].unique())
                
                pilihan_filter = st.selectbox(
                    "📊 Pilih Tampilan Data Analisis:", 
                    daftar_filter,
                    help="Gunakan menu ini untuk menyaring laporan. Pilih 'Keseluruhan' untuk performa total toko, atau pilih nama satu produk untuk melihat laba spesifik produk tersebut."
                )
                
                if pilihan_filter == "Keseluruhan (Semua Produk)":
                    df_filtered = df_clean.copy()
                    judul_ringkasan = "1. Ringkasan Finansial Keseluruhan"
                else:
                    df_filtered = df_clean[df_clean['Nama Barang'] == pilihan_filter].copy()
                    judul_ringkasan = f"1. Ringkasan Finansial: {pilihan_filter}"

                df_keuangan = df_filtered.groupby('Nama Barang').agg({
                    'Pendapatan': 'sum',
                    'Keuntungan': 'sum'
                }).reset_index()
                
                df_keuangan['Modal (HPP)'] = df_keuangan['Pendapatan'] - df_keuangan['Keuntungan']
                df_keuangan['Margin Profit (%)'] = (df_keuangan['Keuntungan'] / df_keuangan['Pendapatan']) * 100
                df_keuangan['Margin Profit (%)'] = df_keuangan['Margin Profit (%)'].fillna(0)
                
                st.markdown("<br>", unsafe_allow_html=True)
                
                st.subheader(judul_ringkasan, help="Metrik di bawah ini adalah kalkulasi total dari seluruh produk yang Anda pilih pada filter di atas.")
                
                total_pendapatan_all = df_keuangan['Pendapatan'].sum()
                total_keuntungan_all = df_keuangan['Keuntungan'].sum()
                total_modal_all = df_keuangan['Modal (HPP)'].sum()
                avg_margin_all = (total_keuntungan_all / total_pendapatan_all * 100) if total_pendapatan_all > 0 else 0
                
                with st.container(border=True):
                    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
                    with col_m1:
                        st.metric(
                            label="Total Pendapatan", 
                            value=f"Rp {total_pendapatan_all:,.0f}", 
                            help="Uang kotor (omset) yang berhasil didapatkan dari hasil transaksi penjualan."
                        )
                    with col_m2:
                        st.metric(
                            label="Estimasi Total Modal", 
                            value=f"Rp {total_modal_all:,.0f}", 
                            help="Harga Pokok Penjualan (HPP). Ini adalah uang modal awal / kulakan barang. Dihitung dari (Pendapatan - Keuntungan)."
                        )
                    with col_m3:
                        st.metric(
                            label="Total Keuntungan", 
                            value=f"Rp {total_keuntungan_all:,.0f}", 
                            help="Laba bersih yang Anda dapatkan (uang masuk setelah dipotong modal awal)."
                        )
                    with col_m4:
                        st.metric(
                            label="Rata-rata Margin", 
                            value=f"{avg_margin_all:.2f}%", 
                            help="Persentase laba murni. Semakin tinggi persentasenya, artinya produk tersebut sangat menguntungkan toko meskipun modalnya kecil."
                        )
                
                st.markdown("<hr>", unsafe_allow_html=True)
                
                st.subheader("2. Tabel Rincian Finansial & Margin per Produk", help="Tabel ini membedah keempat metrik di atas secara rinci untuk masing-masing barang. Anda bisa mengklik judul kolom (misal: Margin Profit) untuk mengurutkan datanya.")
                
                df_tampil = df_keuangan.copy()
                df_tampil['Pendapatan'] = df_tampil['Pendapatan'].apply(lambda x: f"Rp {x:,.0f}")
                df_tampil['Modal (HPP)'] = df_tampil['Modal (HPP)'].apply(lambda x: f"Rp {x:,.0f}")
                df_tampil['Keuntungan'] = df_tampil['Keuntungan'].apply(lambda x: f"Rp {x:,.0f}")
                df_tampil['Margin Profit (%)'] = df_tampil['Margin Profit (%)'].apply(lambda x: f"{x:.2f}%")
                
                st.dataframe(df_tampil, use_container_width=True)
                
                st.markdown("<hr>", unsafe_allow_html=True)
                
                col_g1, col_g2 = st.columns(2)
                
                with col_g1:
                    st.subheader("3. Pendapatan vs Keuntungan", help="Diagram batang ini berfungsi untuk melihat perbandingan secara visual. Porsi berwarna merah muda adalah Pendapatan (omset kotor), sedangkan abu-abu adalah porsi Keuntungannya.")
                    st.write("Melihat perbandingan volume transaksi produk.")
                    chart_data = df_keuangan.set_index('Nama Barang')[['Pendapatan', 'Keuntungan']]
                    st.bar_chart(chart_data)
                
                with col_g2:
                    st.subheader("4. Tingkat Profitabilitas (Margin %)", help="Diagram ini secara otomatis diurutkan dari margin terbesar ke terkecil. Produk yang berada paling atas adalah produk paling 'Efisien & Cuan'. Fokuslah memprioritaskan stok produk tersebut!")
                    st.write("Semakin tinggi, semakin menguntungkan modalnya.")
                    margin_data = df_keuangan.sort_values(by='Margin Profit (%)', ascending=False)
                    chart_margin = margin_data.set_index('Nama Barang')[['Margin Profit (%)']]
                    st.bar_chart(chart_margin)

    # ==========================================================================
    # TAB INPUT DATA BARU (ADMIN)
    # ==========================================================================
    if role_user == "Admin":
        with tab_input:
            st.header("Input Data Baru")
            with st.container(border=True):
                mode_input = st.radio(
                    "Pilih Mode Input Data:", 
                    ["🔄 Update Produk yang Ada", "➕ Tambah Produk Baru"], 
                    horizontal=True
                )
                st.markdown("<hr>", unsafe_allow_html=True)
                
                if mode_input == "🔄 Update Produk yang Ada":
                    daftar_produk_admin = df_clean['Nama Barang'].unique().tolist()
                    nama_barang_final = st.selectbox("Pilih Produk yang akan diperbarui:", daftar_produk_admin)
                else:
                    nama_barang_final = st.text_input("Ketik Nama Produk Baru:", placeholder="Contoh: Tas Kanvas V2")
                    
                st.markdown("<br>", unsafe_allow_html=True)
                keuntungan_baru = st.number_input("Masukkan Keuntungan (Rp)", min_value=0, value=35000, step=1000)
                pendapatan_baru = st.number_input("Masukkan Pendapatan (Rp)", min_value=0, value=179000, step=5000)
                
                st.markdown("<br>", unsafe_allow_html=True)
                submit_admin = st.button("Simpan ke Master Stok", use_container_width=True)

            if submit_admin:
                if not nama_barang_final or not nama_barang_final.strip():
                    st.error("⚠️ Nama produk tidak boleh kosong!")
                else:
                    master_baru = pd.DataFrame([{
                        'Nama Barang': nama_barang_final.strip(), 'Keuntungan': keuntungan_baru, 
                        'Pendapatan': pendapatan_baru, 'Total': 0
                    }])
                    st.session_state['df_master'] = pd.concat([st.session_state['df_master'], master_baru], ignore_index=True)
                    
                    st.session_state['df_master'].to_csv('master_stok_terkini.csv', index=False)
                    
                    st.success(f"✅ Data produk '{nama_barang_final.strip()}' berhasil ditambahkan ke dalam Master Stok.")

    # ==========================================================================
    # TAB MASTER STOK
    # ==========================================================================
    with tab_stok:
        st.header("Master Stok")

        if role_user == "Admin":
            # Fitur hapus baris (khusus Admin): centang kolom "Hapus", lalu klik tombol hapus
            if 'pesan_hapus' in st.session_state:
                st.success(st.session_state.pop('pesan_hapus'))

            df_edit = st.session_state['df_master'].reset_index(drop=True).copy()
            df_edit.insert(0, 'Hapus', False)

            hasil_edit = st.data_editor(
                df_edit,
                use_container_width=True,
                hide_index=True,
                disabled=[c for c in df_edit.columns if c != 'Hapus'],
                column_config={"Hapus": st.column_config.CheckboxColumn("🗑️ Hapus", help="Centang baris yang ingin dihapus.", default=False)},
                key="editor_master_stok"
            )

            baris_dipilih = hasil_edit.index[hasil_edit['Hapus']].tolist()

            if baris_dipilih:
                st.warning(f"⚠️ {len(baris_dipilih)} baris dipilih untuk dihapus. Tindakan ini tidak dapat dibatalkan.")
                if st.button(f"🗑️ Hapus {len(baris_dipilih)} Baris Terpilih", key="btn_hapus_baris"):
                    df_baru = st.session_state['df_master'].reset_index(drop=True).drop(index=baris_dipilih).reset_index(drop=True)
                    st.session_state['df_master'] = df_baru
                    df_baru.to_csv('master_stok_terkini.csv', index=False)
                    st.session_state['pesan_hapus'] = f"✅ {len(baris_dipilih)} baris berhasil dihapus dari Master Stok."
                    st.rerun()
        else:
            st.dataframe(st.session_state['df_master'], use_container_width=True)

        csv_data = st.session_state['df_master'].to_csv(index=False).encode('utf-8')
        st.download_button(label="📥 Unduh Data Master Stok (CSV)", data=csv_data, file_name=f"Master_Stok_Terbaru_{datetime.date.today()}.csv", mime="text/csv")
