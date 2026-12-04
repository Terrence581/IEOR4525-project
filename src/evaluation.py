"""评价函数由 main 在预测完成后调用，不负责训练或切分。

验证阶段：每折 validation 预测完成后计算指标，供 main 汇总和选参数。
测试阶段：方案确定、开发集重训并完成 test 预测后计算最终指标，仅用于报告。
也可读取已保存的预测结果重新汇总或画图，无需重新训练。
"""


def calculate_metrics(y_true, y_pred, y_baseline=None):
    """返回指标字典；validation 和 test 使用相同计算口径。"""
    # TODO：统一指标公式、目标尺度、缺失处理及实际评价样本数。
    # TODO：相对 baseline 的指标仅在双方有效的共同样本上计算。
    # TODO：补充分组评价与绘图；保存结果时标明 split、fold、模型和任务。
    # 本函数只计算成绩；选参数和保存结果由 main 的流程组织。
    raise NotImplementedError("待评价组实现指标计算。")
