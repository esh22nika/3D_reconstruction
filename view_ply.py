import open3d as o3d

pcd = o3d.io.read_point_cloud(
    r"./test/pointcloud/000005.ply"
)

print(pcd)

o3d.visualization.draw_geometries(
    [pcd],
    window_name="PLY Viewer",
    width=1200,
    height=800
)