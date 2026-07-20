#! /usr/bin/env python3

# Copyright © 2021 QYSEA All Rights Resserved
# @Time        : 2021/09/13
# @Author      : LieXiong.lin
# @FileName:      QY_SDK_Info_Manage.py

# This program contains one Classes

# class QYSDKInfoManage:
# It can obtain information of SDK


from qysea.sdk.service import QY_SDK_Info_Service


class QYSDKInfoManage:
    def get_sdk_info(self):
        """
        接口：获取SDK信息
        说明：
            获取当前相机版本信息

        返回值：dict = {'status': '', 'status_code': '', 'text': ''}
        说明：
            dict['status']:
                ok: 获取成功
                error: 获取失败

            dict['text']:
                "QY_SDK_V10020210913": 当前SDK版本为QY_SDK_V10020210913

        :return: dict
        """
        return QY_SDK_Info_Service.QYSDKInfoService().get_sdk_info()

