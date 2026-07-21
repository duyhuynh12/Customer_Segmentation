import streamlit as st
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import plotly.express as px

# 1. Cấu hình trang Web
st.set_page_config(page_title="Customer Segmentation Dashboard", layout="wide")
st.title("🛒 Bảng điều khiển Phân khúc Khách hàng (RFM & K-Means)")
st.markdown("Tải lên tập dữ liệu lịch sử giao dịch để tự động phân tích và phân cụm khách hàng.")

# 2. Tạo nút Upload file
uploaded_file = st.file_uploader("Chọn file dữ liệu CSV (VD: OnlineRetail.csv)", type=["csv"])

if uploaded_file is not None:
    # 3. Đọc dữ liệu
    df = pd.read_csv(uploaded_file, encoding='ISO-8859-1')
    st.success("Tải dữ liệu thành công!")

    with st.spinner('Đang xử lý dữ liệu và chạy mô hình thuật toán...'):
        # --- BẮT ĐẦU ĐOẠN CODE LÀM SẠCH VÀ TÍNH RFM ---
        # 1. Làm sạch dữ liệu
        df_clean = df.dropna(subset=['CustomerID']).copy()
        df_clean = df_clean[(df_clean['Quantity'] > 0) & (df_clean['UnitPrice'] > 0)]
        df_clean['InvoiceDate'] = pd.to_datetime(df_clean['InvoiceDate'])
        df_clean['CustomerID'] = df_clean['CustomerID'].astype(int).astype(str)

        # 2. Tạo cột doanh thu
        df_clean['TotalSum'] = df_clean['Quantity'] * df_clean['UnitPrice']

        # 3. Tìm ngày mốc
        Snapshot_day = df_clean['InvoiceDate'].max() + pd.Timedelta(days=1)

        # 4. Gom nhóm RFM
        rfm = df_clean.groupby('CustomerID').agg({
            'InvoiceDate': 'max',
            'InvoiceNo': 'nunique',
            'TotalSum': 'sum'
        })

        rfm['Recency'] = (Snapshot_day - rfm['InvoiceDate']).dt.days
        rfm = rfm.drop(columns=['InvoiceDate'])
        rfm.rename(columns={
            'InvoiceNo': 'Frequency',
            'TotalSum': 'Monetary'
        }, inplace=True)
        # --- KẾT THÚC ĐOẠN CODE LÀM SẠCH ---

        # 4. Chuẩn hóa và chạy K-Means
        scaler = StandardScaler()
        rfm_scaled = scaler.fit_transform(rfm[['Recency', 'Frequency', 'Monetary']])

        kmeans = KMeans(n_clusters=3, init='k-means++', random_state=42)
        rfm['Cluster'] = kmeans.fit_predict(rfm_scaled)
        rfm['Cluster'] = rfm['Cluster'].astype(str)

        # 5. Hiển thị kết quả lên Web
        st.subheader("📊 Kết quả Phân cụm")
        st.dataframe(rfm.head(10))

        # 6. Vẽ biểu đồ 3D
        st.subheader("🌌 Biểu đồ Không gian 3D")
        fig = px.scatter_3d(
            rfm, x='Recency', y='Frequency', z='Monetary',
            color='Cluster', opacity=0.7,
            color_discrete_map={'0': 'blue', '1': 'red', '2': 'green'}
        )
        st.plotly_chart(fig, use_container_width=True)