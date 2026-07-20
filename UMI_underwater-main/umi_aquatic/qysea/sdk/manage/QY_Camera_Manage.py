#! /usr/bin/env python3

# Copyright © 2021 QYSEA All Rights Resserved
# @Time        : 2021/09/11
# @Author      : LieXiong.lin
# @FileName:      QY_Camera_Manage.py

# This program contains six Classes

# class QYCameraWorkModeManage:
# Method for setting the working mode of the camera and supports 5 modes
# NORMAL_VIDEO_MODE / SLOW_MOTION_MODE / NORMAL_PHOTO_MODE / RAW_PHOTO_MODE / BURST_PHOTO_MODE

# class QYCameraParameterManage:
# Method for setting parameters of each working mode of camera
# such as ISO、WB、EV、Shutter、Resolution,etc

# class QYCameraActionManage:
# Methods for controlling behavior of camera
# such as taking photos / record videos

# class QYCameraMediaStreamManage:
# Methods for obtaining video streams
# such as opening streams, obtaining frames, obtaining frame attributes, etc

# class QYCameraStorageFileManage:
# Method for user to obtain video photo information stored inside camera
# such as obtain file list, file quantity, single file information, downloaded files, etc

# class QYCameraSystemManage:
# Method for setting camera system parameters
# such as restore the factory, format the SD card, obtain the camera version, etc
#


from qysea.sdk.service import QY_Camera_Service


class QyCameraInitManage:
    """

    相机初始化说明：
            在使用相机之前，需要先对相机进行初始化

    """

    def __init__(self):
        self.qy_cam_init_obj = QY_Camera_Service.QyCameraInitService()

    ### 初始化相机API
    def camera_init(self, camera_flag):
        """
        接口：设置相机工作模式
        说明：
            程序启动后首次使用相机之前，需要调用该API对相机进行初始化，在程序结束之前无需重复初始化

        参数：camera_flag
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机


        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 设置成功
                error: 设置失败

            dict['text']:
                "Success": 初始化成功
                "Please pass in the correct parameters": 参数输入错误，或当前模式下不支持该参数
                "Fail"：初始化相机失败

        :param camera_flag: str
        :return: dict
        """
        return self.qy_cam_init_obj.camera_init(camera_flag)


class QYCameraWorkModeManage:

    """

    相机工作模式设置说明：
            在非录像执行状态下，可调用设置工作模式接口切换当前相机工作模式。
    工作模式：
            NORMAL_VIDEO_MODE（普通录像模式）
                注：此模式下支持的相机参数设置：分辨率、测光模式、感光度、白平衡、曝光值、视频制视、视频编码格式
            SLOW_MOTION_MODE（慢速录像模式）
                注：此模式下支持的相机参数设置：分辨率、测光模式、感光度、白平衡、曝光值、视频制视、视频编码格式
            NORMAL_PHOTO_MODE（普通拍照模式）
                注：此模式下支持的相机参数设置：分辨率、快门、测光模式、感光度、白平衡、曝光值
            RAW_PHOTO_MODE（RAW拍照模式）
                注：此模式下支持的相机参数设置：分辨率、快门、测光模式、感光度、白平衡、曝光值
            BURST_PHOTO_MODE（连拍模式）
                注：此模式下支持的相机参数设置：分辨率、连拍张数、测光模式、感光度、白平衡、曝光值

    """

    def __init__(self):
        self.qy_cam_workmode_obj = QY_Camera_Service.QYCameraWorkModeService()

   ### 设置工作模式API
    def set_work_mode(self, camera_flag, mode):
        """
        接口：设置相机工作模式
        说明：
            设置相机的工作模式，拍照、录像

        参数：camera_flag、mode
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机


            mode
            参数类型：str
            参数范围：
                NORMAL_VIDEO_MODE: 普通录像模式，录像执行状态下支持拍照
                SLOW_MOTION_MODE: 慢动作录像模式
                NORMAL_PHOTO_MODE: 普通拍照模式          
                RAW_PHOTO_MODE: RAW拍照模式  
                BURST_PHOTO_MODE: 连拍模式
                            

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 设置成功
                error: 设置失败

            dict['text']:
                "Success": 设置成功
                "Please pass in the correct parameters": 参数输入错误，或当前模式下不支持该参数
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :param mode: str
        :return: dict
        """
        return self.qy_cam_workmode_obj.set_work_mode(camera_flag, mode)


    ### 获取工作模式API
    def get_work_mode(self, camera_flag):
        """
        接口：获取相机工作模式
        说明：
            获取相机的工作模式，拍照、录像

        参数：camera_flag
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 获取成功
                error: 获取失败

            dict['text']:
                NORMAL_VIDEO_MODE: 普通录像模式，录像执行状态下支持拍照
                SLOW_MOTION_MODE: 慢动作录像模式
                NORMAL_PHOTO_MODE: 普通拍照模式
                RAW_PHOTO_MODE: RAW拍照模式
                BURST_PHOTO_MODE: 连拍模式
                
                "Please pass in the correct parameters": 参数输入错误，或当前模式下不支持该参数
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :return: dict
        """
        return self.qy_cam_workmode_obj.get_work_mode(camera_flag)


class QYCameraParameterManage:

    """

    相机参数设置说明：
            在非录像中时，可调用设置相机参数接口设置相机各项参数

    """

    def __init__(self):
        self.qy_cam_param_obj = QY_Camera_Service.QYCameraParameterService()


    ### 设置相机视频主码流分辨率API
    def set_video_main_stream_resolution(self, camera_flag, mode, value):
        """
        接口：设置相机视频主码流分辨率
        说明：
            1.设置相机当前视频模式下的主码流分辨率
            2.注意当前相机工作模式要与设定的分辨率参数对应

        参数：camera_flag、mode、value
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机


            mode
            参数类型：str
            参数范围：
                NORMAL_VIDEO_MODE: 普通录像模式
                SLOW_MOTION_MODE: 慢动作录像模式

            value
            参数类型：str
            参数范围：
                普通录像模式（NTSC制式）支持分辨率为：4K30/1080P120/1080P60/1080P30/720P240/720P120/720P60/720P30
                普通录像模式（PAL制式）支持分辨率为：4K25/1080P100/1080P50/1080P25/720P200/720P100/720P50/720P25
                慢动作录像模式（NTSC制式）支持分辨率为：1080P120/1080P60/720P240/720P120/720P60
                慢动作录像模式（PAL制式）支持分辨率为：1080P100/1080P50/720P200/720P100/720P50
            说明：
                注意，NORMAL_VIDEO_MODE / SLOW_MOTION_MODE 要与设定的分辨率对应

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 设置成功
                error: 设置失败

            dict['text']:
                "Success": 设置成功
                "Please pass in the correct parameters": 参数输入错误，或当前模式下不支持该参数
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :param mode: str
        :param value: str
        :return: dict
        """
        return self.qy_cam_param_obj.set_video_main_stream_resolution(camera_flag, mode, value)


    ### 设置相机照片分辨率API
    def set_photo_resolution(self, camera_flag, mode, value):
        """

        接口：设置相机照片分辨率
        说明：
            1.设置相机当前拍照模式的分辨率
            2.注意当前相机工作模式要与设定的分辨率参数对应

        参数：camera_flag、mode、value
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

            mode
            参数类型：str
            参数范围：
                NORMAL_PHOTO_MODE: 普通拍照模式
                RAW_PHOTO_MODE: RAW拍照模式
                BURST_PHOTO_MODE: 连拍模式

            value
            参数类型：str
            参数范围：
                    12M
                    8M
             说明：
                NORMAL_PHOTO_MODE / RAW_PHOTO_MODE / BURST_PHOTO_MODE 这三种模式都支持12M / 8M的分辨率设置

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 设置成功
                error: 设置失败

            dict['text']:
                "Success": 设置成功
                "Please pass in the correct parameters": 参数输入错误，或当前模式下不支持该参数
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :param mode: str
        :param value: str
        :return: dict
        """
        return self.qy_cam_param_obj.set_photo_resolution(camera_flag, mode, value)


    ### 获取相机视频主码流分辨率API
    def get_video_resolution(self, camera_flag, mode):
        """
        接口：获取相机视频主码流分辨率
        说明：
            获取相机当前视频模式下的主码流分辨率

        参数：camera_flag、mode
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

            mode
            参数类型：str
            参数范围：
                NORMAL_VIDEO_MODE: 普通录像模式
                SLOW_MOTION_MODE: 慢动作录像模式

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 获取成功
                error: 获取失败

            dict['text']:
                普通录像模式（NTSC制式）支持分辨率为：4K30/1080P120/1080P60/1080P30/720P240/720P120/720P60/720P30
                普通录像模式（PAL制式）支持分辨率为：4K25/1080P100/1080P50/1080P25/720P200/720P100/720P50/720P25
                慢动作录像模式（NTSC制式）支持分辨率为：1080P120/1080P60/720P240/720P120/720P60
                慢动作录像模式（PAL制式）支持分辨率为：1080P100/1080P50/720P200/720P100/720P50
                "Please pass in the correct parameters": 参数输入错误，或当前模式下不支持该参数
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :param mode: str
        :return: dict
        """
        return self.qy_cam_param_obj.get_video_resolution(camera_flag, mode)


    ### 设置相机拍照分辨率API
    def get_photo_resolution(self, camera_flag, mode):
        """
        接口：设置相机拍照分辨率
        说明：
            获取相机当前拍照模式下的分辨率

        参数：camera_flag、mode
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

            mode
            参数类型：str
            参数范围：
                NORMAL_PHOTO_MODE: 普通拍照模式
                RAW_PHOTO_MODE: RAW拍照模式
                BURST_PHOTO_MODE: 连拍模式

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 获取成功
                error: 获取失败

            dict['text']:
                "12M": 当前照片分辨率为12MP
                "8M": 当前照片分辨率为8MP
                "Please pass in the correct parameters": 参数输入错误，或当前模式下不支持该参数
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :param mode: str
        :return: dict
        """
        return self.qy_cam_param_obj.get_photo_resolution(camera_flag, mode)


    ### 设置相机子码流分辨率API
    def set_video_sub_stream_resolution(self, camera_flag, value):
        """
        接口：设置相机子码流分辨率
        说明：
            1.设置相机子码流分辨率（实时视频），可根据设备性能做设置
            2.不同运行平台（电脑），解码性能不一致，一般建议480P，可以适用90%以上运行平台

        参数：camera_flag、value
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

            value
            参数类型：str
            参数范围：
                720P
                480P

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 设置成功
                error: 设置失败

            dict['text']:
                "Success": 设置成功
                "Please pass in the correct parameters": 参数输入错误，或当前模式下不支持该参数
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :param value: str
        :return: dict
        """
        return self.qy_cam_param_obj.set_video_sub_stream_resolution(camera_flag, value)


    ### 获取相机子码流分辨率API
    def get_video_sub_stream_resolution(self, camera_flag):
        """
        接口：获取相机子码流分辨率
        说明：
            获取相机子码流分辨率（实时视频）

        参数：camera_flag、mode、value
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 获取成功
                error: 获取失败

            dict['text']:
                "720P": 当前子码流分辨率为720P
                "480P": 当前子码流分辨率为480P
                "Please pass in the correct parameters": 参数输入错误，或当前模式下不支持该参数
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :return: dict
        """
        return self.qy_cam_param_obj.get_video_sub_stream_resolution(camera_flag)



    ### 设置相机子码流码率API
    def set_video_sub_stream_bitrate(self, camera_flag, value):
        """
        接口：设置相机子码流码率
        说明：
            1.设置相机子码流码率（实时视频），可根据设备性能做设置
            2.不同运行平台（电脑），解码性能不一致，一般建议设置为2M，可以通用90%运行平台

        参数：camera_flag、value
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

            value
            参数类型：str
            参数范围：
                1M / 2M / 3M / 4M / 5M / 6M / 7M / 8M

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 设置成功
                error: 设置失败

            dict['text']:
                "Success": 设置成功
                "Please pass in the correct parameters": 参数输入错误，或当前模式下不支持该参数
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :param value: str
        :return: dict
        """
        return self.qy_cam_param_obj.set_video_sub_stream_bitrate(camera_flag, value)


    ### 获取相机子码流码率API
    def get_video_sub_stream_bitrate(self, camera_flag):
        """
        接口：获取相机子码流码率
        说明：
            获取相机子码流码率（实时视频）

        参数：camera_flag、value
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 设置成功
                error: 设置失败

            dict['text']:
                "5M": 当前相机子码流码率为5M（此为举例）
                "Please pass in the correct parameters": 参数输入错误，或当前模式下不支持该参数
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :return: dict
        """
        return self.qy_cam_param_obj.get_video_sub_stream_bitrate(camera_flag)



    ### 设置相机视频编码格式API
    def set_video_encode_type(self, camera_flag, mode, encode_type):
        """
        接口：设置相机视频编码格式
        说明：
            1.设置相机当前视频模式下编码格式
            2.此功能仅对 NORMAL_VIDEO_MODE / SLOW_MOTION_MODE 有效

        参数：camera_flag、mode、encode_type
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

            mode
            参数类型：str
            参数范围：
                NORMAL_VIDEO_MODE: 普通录像模式
                SLOW_MOTION_MODE: 慢动作录像模式

            encode_type
            参数类型：str
            参数范围：
                H.264
                H.265
            说明：
                NORMAL_VIDEO_MODE / SLOW_MOTION_MODE 都支持

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 设置成功
                error: 设置失败

            dict['text']:
                "Success": 设置成功
                "Please pass in the correct parameters": 参数输入错误，或当前模式下不支持该参数
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :param mode: str
        :param encode_type: str
        :return: dict
        """
        return self.qy_cam_param_obj.set_video_encode_type(camera_flag, mode, encode_type)



    ### 获取相机视频编码格式API
    def get_video_encode_type(self, camera_flag, mode):
        """
        接口：获取相机视频编码格式
        说明：
            获取相机当前视频模式下编码格式

        参数：camera_flag、mode
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

            mode
            参数类型：str
            参数范围：
                NORMAL_VIDEO_MODE: 普通录像模式
                SLOW_MOTION_MODE: 慢动作录像模式

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 获取成功
                error: 获取失败

            dict['text']:
                "H.264": 当前视频模式的编码格式为H.264
                "H.265": 当前视频模式的编码格式为H.265
                "Please pass in the correct parameters": 参数输入错误，或当前模式下不支持该参数
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :param mode: str
        :return: dict
        """
        return self.qy_cam_param_obj.get_video_encode_type(camera_flag, mode)



    ### 设置相机视频制式API
    def set_video_standard(self, camera_flag, value):
        """
        接口：设置相机视频制式
        说明：
            1.设置相机主码流视频制式
            2.此功能仅对 NORMAL_VIDEO_MODE / SLOW_MOTION_MODE 有效

        参数：camera_flag、value
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

            value
            参数类型：str
            参数范围：
                NTSC
                PAL

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 设置成功
                error: 设置失败

            dict['text']:
                "Success": 设置成功
                "Please pass in the correct parameters": 参数输入错误，或当前模式下不支持该参数
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :param value: str
        :return: dict
        """
        return self.qy_cam_param_obj.set_video_standard(camera_flag, value)


    ### 获取相机视频制式API
    def get_video_standard(self, camera_flag):
        """
        接口：获取相机视频制式
        说明：
            获取相机主码流视频制式

        参数：camera_flag
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 获取成功
                error: 获取失败

            dict['text']:
                "NTSC": 当前视频制式为NTSC
                "PAL": 当前视频制式为PAL
                "Please pass in the correct parameters": 参数输入错误，或当前模式下不支持该参数
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :return: dict
        """
        return self.qy_cam_param_obj.get_video_standard(camera_flag)


    ### 设置视频测光模式API
    def set_video_metering_mode(self, camera_flag, mode, value):
        """
        接口：设置视频测光模式
        说明：
            设置相机视频测光模式

        参数：camera_flag、mode、value
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

            mode
            参数类型：str
            参数范围：
                NORMAL_VIDEO_MODE: 普通录像模式
                SLOW_MOTION_MODE: 慢动作录像模式

            value
            参数类型：str
            参数范围：
                Center: 中心测光
                Average: 平均测光
                Spot: 点测光

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 设置成功
                error: 设置失败

            dict['text']:
                "Success": 设置成功
                "Please pass in the correct parameters": 参数输入错误，或当前模式下不支持该参数
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :param mode: str
        :param value: str
        :return: dict
        """
        return self.qy_cam_param_obj.set_video_metering_mode(camera_flag, mode, value)


    ### 设置拍照测光模式API
    def set_photo_metering_mode(self, camera_flag, mode, value):
        """
        接口：设置拍照测光模式
        说明：
            设置相机拍照测光模式

        参数：camera_flag、mode、value
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

            mode
            参数类型：str
            参数范围：
                NORMAL_PHOTO_MODE: 普通拍照模式
                RAW_PHOTO_MODE: RAW拍照模式
                BURST_PHOTO_MODE: 连拍模式

            value
            参数类型：str
            参数范围：
                Center: 中心测光
                Average: 平均测光
                Spot: 点测光

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 设置成功
                error: 设置失败

            dict['text']:
                "Success": 设置成功
                "Please pass in the correct parameters": 参数输入错误，或当前模式下不支持该参数
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :param mode: str
        :param value: str
        :return: dict
        """
        return self.qy_cam_param_obj.set_photo_metering_mode(camera_flag, mode, value)


    ### 获取视频测光模式API
    def get_video_metering_mode(self, camera_flag, mode):
        """
        接口：获取视频测光模式
        说明：
            获取相机视频测光模式

        参数：camera_flag、mode
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

            mode
            参数类型：str
            参数范围：
                NORMAL_VIDEO_MODE: 普通录像模式
                SLOW_MOTION_MODE: 慢动作录像模式

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 获取成功
                error: 获取失败

            dict['text']:
                "Center"/"Average"/"Spot"
                "Please pass in the correct parameters": 参数输入错误，或当前模式下不支持该参数
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :param mode: str
        :return: dict
        """
        return self.qy_cam_param_obj.get_video_metering_mode(camera_flag, mode)


    ### 获取拍照测光模式API
    def get_photo_metering_mode(self, camera_flag, mode):
        """
        接口：获取拍照测光模式
        说明：
            获取相机拍照测光模式

        参数：camera_flag、mode
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

            mode
            参数类型：str
            参数范围：
                NORMAL_PHOTO_MODE: 普通拍照模式
                RAW_PHOTO_MODE: RAW拍照模式
                BURST_PHOTO_MODE: 连拍模式

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 获取成功
                error: 获取失败

            dict['text']:
                "Center"/"Average"/"Spot"
                "Please pass in the correct parameters": 参数输入错误，或当前模式下不支持该参数
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :param mode: str
        :return: dict
        """
        return self.qy_cam_param_obj.get_photo_metering_mode(camera_flag, mode)



    ### 设置视频感光度API
    def set_video_iso(self, camera_flag, mode, value):
        """
        接口：设置视频感光度
        说明：
            设置相机视频模式下的感光度

        参数：camera_flag、mode、value
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

            mode
            参数类型：str
            参数范围：
                NORMAL_VIDEO_MODE: 普通录像模式
                SLOW_MOTION_MODE: 慢动作录像模式

            value
            参数类型：str
            参数范围：
                "Auto"
                "100"
                "150"
                "200"
                "300"
                "400"
                "600"
                "800"
                "1600"
                "3200"
                "6400"

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 设置成功
                error: 设置失败

            dict['text']:
                "Success": 设置成功
                "Please pass in the correct parameters": 参数输入错误，或当前模式下不支持该参数
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :param mode: str
        :param value: str
        :return: dict
        """
        return self.qy_cam_param_obj.set_video_iso(camera_flag, mode, value)



    ### 设置拍照感光度API
    def set_photo_iso(self, camera_flag, mode, value):
        """
        接口：设置拍照感光度
        说明：
            设置相机拍照模式下的感光度

        参数：camera_flag、mode、value
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

            mode
            参数类型：str
            参数范围：
                NORMAL_PHOTO_MODE: 普通拍照模式
                RAW_PHOTO_MODE: RAW拍照模式
                BURST_PHOTO_MODE: 连拍模式

            value
            参数类型：str
            参数范围：
                "Auto"
                "100"
                "150"
                "200"
                "300"
                "400"
                "600"
                "800"
                "1600"
                "3200"
                "6400"

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 设置成功
                error: 设置失败

            dict['text']:
                "Success": 设置成功
                "Please pass in the correct parameters": 参数输入错误，或当前模式下不支持该参数
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :param mode: str
        :param value: str
        :return: dict
        """
        return self.qy_cam_param_obj.set_photo_iso(camera_flag, mode, value)



    ### 获取视频感光度API
    def get_video_iso(self, camera_flag, mode):
        """
        接口：获取相机视频曝光度
        说明：
            获取相机视频模式下的曝光度

        参数：camera_flag、mode
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

            mode
            参数类型：str
            参数范围：
                NORMAL_VIDEO_MODE: 普通录像模式
                SLOW_MOTION_MODE: 慢动作录像模式

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 获取成功
                error: 获取失败

            dict['text']:
                "Auto"/"100"/"150"/"200"/"300"/"400"/"600"/"800"/"1600"/"3200"/"6400"
                "please pass in the correct camera type": 相机类型输入错误，如"MAIN_CAMERA"需要全部大写
                "Please pass in the correct parameters": 参数输入错误，或当前模式下不支持该参数
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :param mode: str
        :return: dict
        """
        return self.qy_cam_param_obj.get_video_iso(camera_flag, mode)



    ### 获取拍照感光度API
    def get_photo_iso(self, camera_flag, mode):
        """
        接口：获取拍照感光度
        说明：
            获取相机拍照模式下的感光度

        参数：camera_flag、mode
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

            mode
            参数类型：str
            参数范围：
                NORMAL_PHOTO_MODE: 普通拍照模式
                RAW_PHOTO_MODE: RAW拍照模式
                BURST_PHOTO_MODE: 连拍模式

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 获取成功
                error: 获取失败

            dict['text']:
                "Auto"/"100"/"150"/"200"/"300"/"400"/"600"/"800"/"1600"/"3200"/"6400"
                "please pass in the correct camera type": 相机类型输入错误，如"MAIN_CAMERA"需要全部大写
                "Please pass in the correct parameters": 参数输入错误，或当前模式下不支持该参数
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :param mode: str
        :return: dict
        """
        return self.qy_cam_param_obj.get_photo_iso(camera_flag, mode)



    ### 设置视频曝光度API
    def set_video_exposure(self, camera_flag, mode, value):
        """
        接口：设置视频曝光度
        说明：
            设置相机视频模式下的曝光度

        参数：camera_flag、mode、value
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

            mode
            参数类型：str
            参数范围：
                NORMAL_VIDEO_MODE: 普通录像模式
                SLOW_MOTION_MODE: 慢动作录像模式

            value
            参数类型：str
            参数范围：
                "+3"
                "+2"
                "+1.5"
                "+1"
                "+0.5"
                "0"
                "-0.5"
                "-1"
                "-1.5"
                "-2"
                "-3"

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 设置成功
                error: 设置失败

            dict['text']:
                "Success": 设置成功
                "please pass in the correct camera type": 相机类型输入错误，如"MAIN_CAMERA"需要全部大写
                "Please pass in the correct parameters": 参数输入错误，或当前模式下不支持该参数
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :param mode: str
        :param value: str
        :return: dict
        """
        return self.qy_cam_param_obj.set_video_exposure(camera_flag, mode, value)


    ### 设置拍照曝光度API
    def set_photo_exposure(self, camera_flag, mode, value):
        """
        接口：设置拍照曝光度
        说明：
            设置相机拍照模式下的曝光度

        参数：camera_flag、mode、value
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

            mode
            参数类型：str
            参数范围：
                NORMAL_PHOTO_MODE: 普通拍照模式
                RAW_PHOTO_MODE: RAW拍照模式
                BURST_PHOTO_MODE: 连拍模式

            value
            参数类型：str
            参数范围：
                "+3"
                "+2"
                "+1.5"
                "+1"
                "+0.5"
                "0"
                "-0.5"
                "-1"
                "-1.5"
                "-2"
                "-3"

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 设置成功
                error: 设置失败

            dict['text']:
                "Success": 设置成功
                "please pass in the correct camera type": 相机类型输入错误，如"MAIN_CAMERA"需要全部大写
                "Please pass in the correct parameters": 参数输入错误，或当前模式下不支持该参数
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :param mode: str
        :param value: str
        :return: dict
        """
        return self.qy_cam_param_obj.set_photo_exposure(camera_flag, mode, value)


    ### 获取视频曝光度API
    def get_video_exposure(self, camera_flag, mode):
        """
        接口：获取视频曝光度
        说明：
            获取相机视频模式下的曝光度

        参数：camera_flag、mode
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

            mode
            参数类型：str
            参数范围：
                NORMAL_VIDEO_MODE: 普通录像模式
                SLOW_MOTION_MODE: 慢动作录像模式

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 获取成功
                error: 获取失败

            dict['text']:
                "+3"/"+2"/"+1.5"/"+1"/"+0.5"/"0"/"-0.5"/"-1"/"-1.5"/"-2"/"-3"
                "please pass in the correct camera type": 相机类型输入错误，如"MAIN_CAMERA"需要全部大写
                "Please pass in the correct parameters": 参数输入错误，或当前模式下不支持该参数
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :param mode: str
        :param value: str
        :return: dict
        """
        return self.qy_cam_param_obj.get_video_exposure(camera_flag, mode)


    ### 获取拍照曝光度API
    def get_photo_exposure(self, camera_flag, mode):
        """
        接口：获取拍照曝光度
        说明：
            获取相机拍照模式下的曝光度

        参数：camera_flag、mode
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

            mode
            参数类型：str
            参数范围：
                NORMAL_PHOTO_MODE: 普通拍照模式
                RAW_PHOTO_MODE: RAW拍照模式
                BURST_PHOTO_MODE: 连拍模式

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 获取成功
                error: 获取失败

            dict['text']:
                "+3"/"+2"/"+1.5"/"+1"/"+0.5"/"0"/"-0.5"/"-1"/"-1.5"/"-2"/"-3"
                "please pass in the correct camera type": 相机类型输入错误，如"MAIN_CAMERA"需要全部大写
                "Please pass in the correct parameters": 参数输入错误，或当前模式下不支持该参数
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :param mode: str
        :param value: str
        :return: dict
        """
        return self.qy_cam_param_obj.get_photo_exposure(camera_flag, mode)


    ### 设置视频白平衡API
    def set_video_white_balance(self, camera_flag, mode, value):
        """
        接口：设置视频白平衡
        说明：
            设置相机视频模式下的白平衡参数

        参数：camera_flag、mode、value
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

            mode
            参数类型：str
            参数范围：
                NORMAL_VIDEO_MODE: 普通录像模式
                SLOW_MOTION_MODE: 慢动作录像模式

            value
            参数类型：str
            参数范围：
                "Auto"
                "2500K"
                "2700K"
                "3000K"
                "3500K"
                "4000K"
                "4500K"
                "5000K"
                "5500K"
                "6000K"
                "6500K"
                "7000K"
                "7500K"
                "8000K"

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 设置成功
                error: 设置失败

            dict['text']:
                "Success": 设置成功
                "please pass in the correct camera type": 相机类型输入错误，如"MAIN_CAMERA"需要全部大写
                "Please pass in the correct parameters": 参数输入错误，或当前模式下不支持该参数
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :param mode: str
        :param value: str
        :return: dict
        """
        return self.qy_cam_param_obj.set_video_white_balance(camera_flag, mode, value)


    ### 设置拍照白平衡API
    def set_photo_white_balance(self, camera_flag, mode, value):
        """
        接口：设置拍照白平衡
        说明：
            设置相机拍照模式下的白平衡参数

        参数：camera_flag、mode、value
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

            mode
            参数类型：str
            参数范围：
                NORMAL_PHOTO_MODE: 普通拍照模式
                RAW_PHOTO_MODE: RAW拍照模式
                BURST_PHOTO_MODE: 连拍模式

            value
            参数类型：str
            参数范围：
                "Auto"
                "2500K"
                "2700K"
                "3000K"
                "3500K"
                "4000K"
                "4500K"
                "5000K"
                "5500K"
                "6000K"
                "6500K"
                "7000K"
                "7500K"
                "8000K"

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 设置成功
                error: 设置失败

            dict['text']:
                "Success": 设置成功
                "please pass in the correct camera type": 相机类型输入错误，如"MAIN_CAMERA"需要全部大写
                "Please pass in the correct parameters": 参数输入错误，或当前模式下不支持该参数
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :param mode: str
        :param value: str
        :return: dict
        """
        return self.qy_cam_param_obj.set_photo_white_balance(camera_flag, mode, value)


    ### 获取视频白平衡API
    def get_video_white_balance(self, camera_flag, mode):
        """
        接口：获取视频白平衡
        说明：
            获取相机视频模式下的白平衡参数

        参数：camera_flag、mode
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

            mode
            参数类型：str
            参数范围：
                NORMAL_VIDEO_MODE: 普通录像模式
                SLOW_MOTION_MODE: 慢动作录像模式

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 获取成功
                error: 获取失败

            dict['text']:
                "Auto"/"2500K"/"2700K"/"3000K"/"3500K"/"4000K"/"4500K"/"5000K"/"5500K"/"6000K"/"6500K"/"7000K"/"7500K"/"8000K"
                "please pass in the correct camera type": 相机类型输入错误，如"MAIN_CAMERA"需要全部大写
                "Please pass in the correct parameters": 参数输入错误，或当前模式下不支持该参数
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :param mode: str
        :return: dict
        """
        return self.qy_cam_param_obj.get_video_white_balance(camera_flag, mode)


    ### 获取拍照白平衡API
    def get_photo_white_balance(self, camera_flag, mode):
        """
        接口：获取拍照白平衡
        说明：
            获取相机拍照模式下的白平衡参数

        参数：camera_flag、mode
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

            mode
            参数类型：str
            参数范围：
                NORMAL_PHOTO_MODE: 普通拍照模式
                RAW_PHOTO_MODE: RAW拍照模式
                BURST_PHOTO_MODE: 连拍模式

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 获取成功
                error: 获取失败

            dict['text']:
                "Auto"/"2500K"/"2700K"/"3000K"/"3500K"/"4000K"/"4500K"/"5000K"/"5500K"/"6000K"/"6500K"/"7000K"/"7500K"/"8000K"
                "please pass in the correct camera type": 相机类型输入错误，如"MAIN_CAMERA"需要全部大写
                "Please pass in the correct parameters": 参数输入错误，或当前模式下不支持该参数
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :param mode: str
        :return: dict
        """
        return self.qy_cam_param_obj.get_photo_white_balance(camera_flag, mode)


    ### 设置拍照快门API
    def set_photo_shutter(self, camera_flag, mode, value):
        """
        接口：设置拍照快门
        说明：
            设置相机拍照模式下的快门参数

        参数：camera_flag、mode、value
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

            mode
            参数类型：str
            参数范围：
                NORMAL_PHOTO_MODE: 普通拍照模式
                RAW_PHOTO_MODE: RAW拍照模式
                BURST_PHOTO_MODE: 连拍模式

            value
            参数类型：str
            参数范围：
                "Auto"
                "1/5000s"
                "1/1000s"
                "1/500s"
                "1/240s"
                "1/200s"
                "1/120s"
                "1/100s"
                "1/80s"
                "1/60s"
                "1/50s"
                "1/30s"
                "1/25s"
                "1/15s"
                "1/10s"
                "1/5s"

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 设置成功
                error: 设置失败

            dict['text']:
                "Success": 设置成功
                "please pass in the correct camera type": 相机类型输入错误，如"MAIN_CAMERA"需要全部大写
                "Please pass in the correct parameters": 参数输入错误，或当前模式下不支持该参数
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :param mode: str
        :param value: str
        :return: dict
        """
        return self.qy_cam_param_obj.set_photo_shutter(camera_flag, mode, value)


    ### 获取拍照快门API
    def get_photo_shutter(self, camera_flag, mode):
        """
        接口：获取拍照快门
        说明：
            获取相机拍照模式下的快门参数

        参数：camera_flag、mode
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

            mode
            参数类型：str
            参数范围：
                NORMAL_PHOTO_MODE: 普通拍照模式
                RAW_PHOTO_MODE: RAW拍照模式
                BURST_PHOTO_MODE: 连拍模式

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 获取成功
                error: 获取失败

            dict['text']:
                "Auto"/"1/5000s"/"1/1000s"/"1/500s"/"1/240s"/"1/200s"/"1/120s"/"1/100s"/"1/80s"/"1/60s"/"1/50s"/"1/30s"/"1/25s"/"1/15s"/"1/10s"/"1/5s"
                "please pass in the correct camera type": 相机类型输入错误，如"MAIN_CAMERA"需要全部大写
                "Please pass in the correct parameters": 参数输入错误，或当前模式下不支持该参数
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :param mode: str
        :return: dict
        """
        return self.qy_cam_param_obj.get_photo_shutter(camera_flag, mode)


    ### 设置连拍数量API
    def set_burst_rate(self, camera_flag, value):
        """
        接口：设置连拍数量
        说明：
            1.设置相机连拍模式下的单次连拍的张数
            2.此功能仅对 BURST_PHOTO_MODE 有效

        参数：camera_flag、mode、value
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

            value
            参数类型：int
            参数范围：
                3
                5
                10
                15

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 设置成功
                error: 设置失败

            dict['text']:
                "Success": 设置成功
                "please pass in the correct camera type": 相机类型输入错误，如"MAIN_CAMERA"需要全部大写
                "Please pass in the correct parameters": 参数输入错误，或当前模式下不支持该参数
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :param value: int
        :return: dict
        """
        return self.qy_cam_param_obj.set_burst_rate(camera_flag, value)


    ### 获取连拍数量API
    def get_burst_rate(self, camera_flag):
        """
        接口：获取连拍数量
        说明：
            获取相机连拍模式下的单次连拍的张数

        参数：camera_flag
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 获取成功
                error: 获取失败

            dict['text']:
                "3Photos"/"5Photos"/"10Photos"/"15Photos"
                "please pass in the correct camera type": 相机类型输入错误，如"MAIN_CAMERA"需要全部大写
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :return: dict
        """
        return self.qy_cam_param_obj.get_burst_rate(camera_flag)


class QYCameraActionManage:

    """
    相机行为说明：
            开始录像 / 停止录像 / 拍照
    """

    def __init__(self):
        self.qy_cam_action_obj = QY_Camera_Service.QYCameraActionService()


    ### 开始录像API
    def start_record(self, camera_flag="MAIN_CAMERA"):
        """
        接口：开始录像
        说明：
            1.在录像模式下，调用该接口可开始录像
            2.仅支持  NORMAL_VIDEO_MODE / SLOW_MOTION_MODE 
            

        参数：camera_flag
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 执行成功
                error: 执行失败

            dict['text']:
                "Success": 执行成功，开始录像
                "Please pass in the correct parameters": 参数输入错误，或当前模式下不支持该参数
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :return: dict
        """
        return self.qy_cam_action_obj.start_record(camera_flag)


    ### 停止录像API
    def stop_record(self, camera_flag="MAIN_CAMERA"):
        """
        接口：停止录像
        说明：
            1.在录像模式下，调用该接口可停止录像
            2.前置条件是已经开始录像，否则会返回error信息

        参数：camera_flag
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 执行成功
                error: 执行失败

            dict['text']:
                "Success": 执行成功，录像停止
                "Please pass in the correct parameters": 参数输入错误，或当前非录像状态
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :return: dict
        """
        return self.qy_cam_action_obj.stop_record(camera_flag)


    ### 获取相机录制状态API
    def get_record_status(self, camera_flag="MAIN_CAMERA"):
        """
        接口：获取相机录制状态
        说明：
            在录像模式下，调用该接口获取当前录制状态以及录制时间

        参数：camera_flag
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 获取成功
                error: 获取失败

            dict['text']:
                "Recorded duration: 60s": 当前为录制状态，已录制60秒（举例）
                "Non recording status": 当前非录制状态
                "Please pass in the correct parameters": 参数输入错误，或当前非录像状态
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :return: dict
        """
        return self.qy_cam_action_obj.get_record_status(camera_flag)


    ### 录制期间拍摄照片API
    def take_photo_during_recording(self, camera_flag="MAIN_CAMERA"):
        """
        接口：录制期间拍摄照片
        说明：
            1.在普通录像模式，且在录制状态下，调用该接口可拍摄照片
            2.仅支持  NORMAL_VIDEO_MODE

        参数：camera_flag
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 执行成功
                error: 执行失败

            dict['text']:
                "Success": 拍照成功
                "Not NORMAL_VIDEO_MODE now": 当前非普通录像模式
                "Please pass in the correct parameters": 参数输入错误
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :return: dict
        """
        return self.qy_cam_action_obj.take_photo_during_recording(camera_flag)


    ### 拍摄照片API
    def take_photo_normal(self, camera_flag="MAIN_CAMERA"):
        """
        接口：拍摄照片
        说明：
            1.在拍照模式下，调用该接口可拍摄照片
            2.仅支持  NORMAL_PHOTO_MODE / RAW_PHOTO_MODE / BURST_PHOTO_MODE

        参数：camera_flag
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 执行成功
                error: 执行失败

            dict['text']:
                "Success": 拍照成功
                "Video mode now": 当前为视频模式，无法拍照
                "Please pass in the correct parameters": 参数输入错误
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :return: dict
        """
        return self.qy_cam_action_obj.take_photo_normal(camera_flag)


class QYCameraMediaStreamManage:
    """
    相机视频流控制说明：
            .获取打开视频
            .获取视频一帧
            .获取视频帧的属性
            .获取视频流打开后的句柄
            .关闭视频流
    """

    def __init__(self):
        self.qy_media_stream_obj = QY_Camera_Service.QYCameraMediaStreamService()


    ### 捕获视频流API
    def capture_video(self, camera_flag='MAIN_CAMERA', stream_flag='SUB_STREAM'):
        """
        接口：捕获视频流
        说明：
            1.在获取视频帧等其他方法前，需要先捕获视频流
            2.根据设备性能选择子码流或主码流

        参数：camera_flag、stream_flag
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

            stream_flag
            参数类型：str
            参数范围：
                "SUB_STREAM": 相机子码流
                    由QYCameraParameterManage类下的get_video_sub_stream_resolution()与get_video_sub_stream_bitrate()决定子码流分辨率与码率
                "MAIN_STREAM": 相机主码流
                    由QYCameraParameterManage类下的set_video_main_stream_resolution()决定主码流分辨率

        返回值：bool/str
        说明：
            该接口有两种类型的返回值，当参数错误或未连接ROV时，返回值为字符串；否则为布尔值

            bool:
                True: 视频流捕获成功，可进行获取视频帧等其他操作
                False: 视频流捕获失败，需重试或检查相机

            str:
                "Success": 设置成功
                "please pass in the correct camera type": 相机类型输入错误，如"MAIN_CAMERA"需要全部大写
                "please pass in the correct stream parameters": 视频流参数输入错误，应为"SUB_STREAM"/"MAIN_STREAM"
                "Please check the ROV connection"：与ROV连接超时（请检查RC_WIFI连接）

        :param camera_flag: str
        :param stream_flag: str
        :return: bool/str
        """
        return self.qy_media_stream_obj.capture_video(camera_flag, stream_flag)


    ### 获取视频帧API
    def get_frame(self):
        """
        接口：获取视频帧
        说明：
            1.在capture_video（捕获视频流）接口调用成功后，可调用该接口获取视频帧
            2.根据返回值(tuple)第一位来判断当前视频帧是否成功获取
                若为False，则需要先调用close_video()接口，再重新调用capture_video()接口
                若为True，则表示视频帧成功获取，返回值(tuple)第二位为视频帧

        返回值：tuple, <class 'bool'>, <class 'numpy.ndarray'> or str
        说明：
            tuple[0]:
                True: 视频帧获取成功
                False: 视频帧获取失败，需要先调用close_video()接口，再重新调用capture_video()接口

            tuple[1]: 获取到的视频帧，类型为'numpy.ndarray'

            "please run capture video": 未先调用capture_video()接口

        :return: tuple, <class 'bool'>, <class 'numpy.ndarray'>
        """
        return self.qy_media_stream_obj.get_frame()


    ### 获取视频帧宽高API
    def get_w_h(self):
        """
        1920.0 * 1080.0
        接口：获取视频帧宽高
        说明：
            在capture_video（捕获视频流）接口调用成功后，可调用该接口获取视频画面宽高度

        返回值：str
        说明：
            "1920.0 * 1080.0": 当前视频画面宽度为1920，高度为1080
            "please run capture video": 未先调用capture_video()接口
        :return: str
        """
        return self.qy_media_stream_obj.get_w_h()


    ### 显示视频画面API
    def show_video(self):
        """
        接口：显示视频画面
        说明：
            1.在capture_video（捕获视频流）接口调用成功后，可调用该接口显示视频画面
            2.按键盘Esc键可退出播放

        返回值：None or str
        说明：
            若视频正常播放，则该接口无返回值
            "please run capture video": 未先调用capture_video()接口
            "On Linux, 'show_video' funtion uses X, so the following must be true: An X server must be running.":
                Linux系统桌面版才可调用该接口, 服务器版无法调用

        :return: None/str
        """
        return self.qy_media_stream_obj.show_video()


    ### 获取视频句柄API
    def get_video_handle(self):
        """
        接口：获取视频句柄
        说明：
            1.在capture_video（捕获视频流）接口调用成功后，可调用该接口获取视频句柄
            2.该接口返回一个cv2.VideoCapture对象，获取该对象后可调用opencv方法


        返回值：<class 'cv2.VideoCapture'> or str
        说明：
            该接口返回一个cv2.VideoCapture对象，获取该对象后可调用opencv方法对视频帧进行操作
            "please run capture video": 未先调用capture_video()接口

        :return: <class 'cv2.VideoCapture'>
        """
        return self.qy_media_stream_obj.get_video_handle()


    ### 关闭视频流API
    def close_video(self):
        """
        接口：关闭视频流
        说明：
            1.结束视频帧获取后，需调用该接口关闭视频流
            2.若get_frame()返回值tuple第一位为False，需调用该接口关闭视频流后，重新调用capture_video()

        返回值：None or str
        说明：
            正常关闭时，该接口无返回值
            "please run capture video": 未先调用capture_video()接口

        :return: None or str
        """
        return self.qy_media_stream_obj.close_video()


class QYCameraStorageFileManage:
    """
    相机内存储视频照片文件方法：
            .获取文件列表
            .获取SD容量信息
            .获取文件数量
            .获取文件信息
            .下载视频
            .删除文件
    """

    def __init__(self):
        self.qy_storage_file_obj = QY_Camera_Service.QYCameraStorageFileService()


    ### 获取SD卡信息API
    def get_sd_info(self, camera_flag):
        """
        接口：获取SD卡信息
        说明：
            获取当前SD卡信息接口，包括SD卡状态、SD卡总容量、SD卡已用容量

        参数：camera_flag
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 获取成功
                error: 获取失败

            dict['text']:
                "sd_state=SDOK; total=121911 MB; used=5120 MB": SD卡状态正常；总容量为121911MB；已使用5120MB
                "Please pass in the correct parameters": 相机类型输入错误，如"MAIN_CAMERA"需要全部大写
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :return: dict
        """
        return self.qy_storage_file_obj.get_sd_info(camera_flag)


    ### 获取文件列表API
    def get_file_list(self, camera_flag, start_num=0, end_num=5):
        """
        接口：获取文件列表
        说明：
            1.获取当前相机SD卡中的文件列表接口。
            2.包含文件路径 +文件名。

        参数：camera_flag、start_num、end_num
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

            start_num
            参数类型：int
            参数范围：
                0-100

            end_num
            参数类型：int
            参数范围：
                0-100, 且需要大于或等于start_num
            举例:
                若需要获取相机最新录制的6个视频文件，则start_num为0，end_num为5

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 获取成功
                error: 获取失败

            dict['text']:
                "sd/DCIM/100MEDIA/SLOW0016.MP4;sd/DCIM/100MEDIA/SING0015.JPG;": 文件路径+文件名（举例说明）
                "Please pass in the correct parameters": 参数输入错误
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :param start_num: int
        :param end_num: int
        :return: dict
        """
        return self.qy_storage_file_obj.get_file_list(camera_flag, start_num, end_num)


    ### 获取文件信息列表API
    def get_file_info_list(self, camera_flag, start_num=1, end_num=5):
        """
        接口：获取文件信息列表
        说明：
            1.获取当前相机SD卡中的文件信息列表接口。
            2.包含文件路径 +文件名、文件创建时间、文件时长、文件大小（单位：字节）

        参数：camera_flag、start_num、end_num
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

            start_num
            参数类型：int
            参数范围：
                1-100

            end_num
            参数类型：int
            参数范围：
                1-100, 且需要大于或等于start_num
            举例:
                若需要获取相机最新录制的6个视频文件，则start_num为1，end_num为6

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 获取成功
                error: 获取失败

            dict['text']:
                "{"path":"sd/DCIM/100MEDIA/SLOW0016.MP4","create":"2021/09/12 19:29:14","time":"47","size":"45117783"}": 文件路径+文件名、文件创建时间、文件时长、文件大小（单位：字节）(举例说明)
                "Please pass in the correct parameters": 参数输入错误
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :param start_num: int
        :param end_num: int
        :return: dict
        """
        return self.qy_storage_file_obj.get_file_info_list(camera_flag, start_num, end_num)


    ### 获取文件数量API
    def get_file_count(self, camera_flag):
        """
        接口：获取文件数量
        说明：
            1.获取当前相机SD卡中的文件数量接口。
            2.文件数量包含视频与照片的总数

        参数：camera_flag
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 获取成功
                error: 获取失败

            dict['text']:
                "20": 当前相机SD卡文件数量为20个（举例说明）
                "Please pass in the correct parameters": 参数输入错误
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :return: dict
        """
        return self.qy_storage_file_obj.get_file_count(camera_flag)


    ### 获取单个文件信息API
    def get_single_file_info(self, camera_flag, file_path):
        """
        接口：获取单个文件信息
        说明：
            1.获取当前相机SD卡中的单个文件详细信息。
            2.信息包含文件大小（字节）、文件时长、创建时间

        参数：camera_flag、file_path
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

            file_path
            参数类型：str
            参数范围：
                eg. sd/DCIM/100MEDIA/NORM0011.MP4
                文件路径通过get_file_list()或get_file_info_list()可获取

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 获取成功
                error: 获取失败

            dict['text']:
                "size=45117783; time=47; create_time=2021/09/12 19:29:14": size单位为字节、time单位为秒、创建时间（举例说明）
                "Please pass in the correct parameters": 参数输入错误
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :param file_path: str
        :return: dict
        """
        return self.qy_storage_file_obj.get_single_file_info(camera_flag, file_path)


    ### 下载文件接口API
    def download_file(self, camera_flag, file_path, dir_path):
        """
        接口：下载文件接口
        说明：
            1.下载当前相机SD卡中的视频、照片接口。
            2.下载路径需为绝对路径，且仅支持纯英文路径。

        参数：camera_flag、file_path、dir_path
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

            file_path
            参数类型：str
            参数范围：
                eg. sd/DCIM/100MEDIA/NORM0011.MP4
                文件路径通过get_file_list()或get_file_info_list()可获取

            dir_path
            参数类型：str
            参数范围：
                eg. r"D:\QYSea\Camera_File"

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 执行成功
                error: 执行失败

            dict['text']:
                "Preparing to download file": 初始化成功，正在准备下载文件
                "Please pass in the correct parameters": 参数输入错误
                "Dir creation failed": 文件夹创建失败，需确认权限是否正常，可使用管理员权限运行后再尝试调用接口
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :param file_path: str
        :param dir_path: str
        :return: dict
        """
        return self.qy_storage_file_obj.download_file(camera_flag, file_path, dir_path)


    ### 获取文件下载状态API
    def get_download_status(self, camera_flag):
        """
        接口：获取文件下载状态
        说明：
            1.获取当前文件下载状态
            2.不包含下载进度

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 获取成功
                error: 获取失败

            dict['text']:
                "Preparing to download file": 初始化成功，正在准备下载文件
                "File downloading": 文件下载中
                "File downloaded successfully, file_size: 15 MB": 文件下载文成，文件大小为15MB
                "No file downloaded": 当前没有正在下载的文件

        :return: dict
        """
        return self.qy_storage_file_obj.get_download_status(camera_flag)


    ### 删除单个文件API
    def delete_single_file(self, camera_flag, file_path):
        """
        接口：删除单个文件
        说明：
            1.删除相机中指定的单个文件。
            2.注意，文件删除后无法恢复。

        参数：camera_flag、file_path
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

            file_path
            参数类型：str
            参数范围：
                eg. sd/DCIM/100MEDIA/NORM0011.MP4
                文件路径通过get_file_list()或get_file_info_list()可获取

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 执行成功
                error: 执行失败

            dict['text']:
                "Success": 文件删除成功
                "Please pass in the correct parameters": 参数输入错误
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :param file_path: str
        :return: dict
        """
        return self.qy_storage_file_obj.delete_single_file(camera_flag, file_path)


class QYCameraSystemManage:
    """
    相机系统参数方法：
            .恢复出厂
            .格式化SD卡
            .获取相机内时间
            .开启/关闭水印
    """

    def __init__(self):
        self.qy_system_obj = QY_Camera_Service.QYCameraSystemService()


    ### 相机恢复出厂模式API
    def factory_reset(self, camera_flag):
        """
        接口：相机恢复出厂模式
        说明：
            1.相机参数设置恢复出厂模式
            2.恢复出厂设置成功后, 需等待20s后可正常使用
            3.SD卡内容不会删除

        参数：camera_flag
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 执行成功
                error: 执行失败

            dict['text']:
                "Success": 成功恢复出厂设置
                "Please pass in the correct parameters": 参数输入错误
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）
        :param camera_flag: str
        :return: dict
        """
        return self.qy_system_obj.factory_reset(camera_flag)


    ### 相机SD卡格式化API
    def format_sd(self, camera_flag):
        """
        接口：相机SD卡格式化
        说明：
            1.相机SD卡格式化接口
            2.注意，相机SD卡内所有文件均会删除。

        参数：camera_flag
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 执行成功
                error: 执行失败

            dict['text']:
                "Success": 相机SD卡格式化成功
                "Please pass in the correct parameters": 参数输入错误
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :return: dict
        """
        return self.qy_system_obj.format_sd(camera_flag)


    ### 获取相机时间API
    def get_camera_time(self, camera_flag):
        """
        接口：获取相机时间
        说明：
            获取当前相机时间接口

        参数：camera_flag
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 执行成功
                error: 执行失败

            dict['text']:
                "20210913095943": 日期：2021年9月13号 时间：09:59:43（24小时制）（举例说明）
                "Please pass in the correct parameters": 参数输入错误
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :return: dict
        """
        return self.qy_system_obj.get_camera_time(camera_flag)


    ### 获取相机版本API
    def get_camera_version(self, camera_flag):
        """
        接口：获取相机版本
        说明：
            获取当前相机版本信息

        参数：camera_flag
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 获取成功
                error: 获取失败

            dict['text']:
                "20200327": 当前相机版本为20200327（举例说明）
                "Please pass in the correct parameters": 参数输入错误
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :return: dict
        """
        return self.qy_system_obj.get_camera_version(camera_flag)


    ### 时间水印开关API
    def time_stamp_switch(self, camera_flag, status):
        """
        接口：时间水印开关
        说明：
            相机时间水印开关接口

        参数：camera_flag
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

            status
            参数类型：str
            参数范围：
                ON/OFF

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 执行成功
                error: 执行失败

            dict['text']:
                "Success": 时间水印开启/关闭成功
                "Please pass in the correct parameters": 参数输入错误
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :param status: str
        :return: dict
        """
        return self.qy_system_obj.time_stamp_switch(camera_flag, status)


    ### LOGO水印开关API
    def logo_stamp_switch(self, camera_flag, status):
        """
        接口：LOGO水印开关
        说明：
            相机LOGO水印开关接口

        参数：camera_flag
        说明：
            camera_flag
            参数类型：str
            参数范围：
                MAIN_CAMERA：主相机
                SUB_CAMERA：副相机（仅W6支持）
                V6P_QCAMERA：V6P Q相机
                W6_QCAMERA：W6 Q相机

            status
            参数类型：str
            参数范围：
                ON/OFF

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 执行成功
                error: 执行失败

            dict['text']:
                "Success": LOGO水印开启/关闭成功
                "Please pass in the correct parameters": 参数输入错误
                "ConnectTimeout"：与ROV连接超时（请检查RC_WIFI连接）
                "ReceiveTimeout"：接收ROV数据超时（请检查RC_WIFI连接，或者重试）

        :param camera_flag: str
        :param status: str
        :return: dict
        """
        return self.qy_system_obj.logo_stamp_switch(camera_flag, status)


