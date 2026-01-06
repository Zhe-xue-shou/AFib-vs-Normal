% 程序说明
% 功能:基于Bi-LSTM网络对ECG信号进行分类
% 步骤1:加载并检查ECG数据

% 解压下载好的ECG数据
unzip('training2017.zip')

% 将当前工作目录更改为解压后的数据文件夹目录
cd training2017

% 创建一个csv文件记录数据集中文件名与相应的标签
ref = 'REFERENCE.csv';
tbl = readtable(ref,'ReadVariableNames',false);
tbl.Properties.VariableNames = {'Filename','Label'};

% 删除标签为'Other Rhythm'与'Noisy Recording'的信号
toDelete = strcmp(tbl.Label,'O') | strcmp(tbl.Label,'~');
tbl(toDelete,:) = [];

% 加载文件中的所有文件并存储相应的信号数据
H = height(tbl);
for ii = 1:H
    fileData = load([tbl.Filename{ii},'.mat']);
    tbl.Signal{ii} = fileData.val;
end

% 离开当前训练集文件夹
cd ..

% 将数据整理成适合LSTM训练的格式
%!Signals:存储ECG信号数据的元胞数组  
%!Labels:存储ECG信号真实标签的分类数组  
Signals = tbl.Signal;
Labels = categorical(tbl.Label);

% 将以上信号与标签数组存储为MAT文件
save PhysionetData.mat Signals Labels


% 加载重新规整后的ECG数据
load PhysionetData

% 了解ECG数据中AFib信号与正常信号的各自样本量
summary(Labels)

% 生成信号长度的直方图,根据直方图的结果发现大多数信号的长度是 9000(个采样点)
figure;  
L = cellfun(@length,Signals);
h = histogram(L);
xticks(0:3000:18000);
xticklabels(0:3000:18000);
title('Signal Lengths')
xlabel('Length')
ylabel('Count')

% 可视化
% 每个类中一个信号的片段。AFib心跳间隔不规则,而正常心跳呈现规律的周期性。AFib心跳信号还经常缺失P波,P波在正常心跳信号的QRS复合波之前出现。正常信号的绘图中包含了P波和QRS复合波
figure;  
normal = Signals{1};
aFib = Signals{4};
subplot(2,1,1)
plot(normal)
title('Normal Rhythm')
xlim([4000,5200])
ylabel('Amplitude (mV)')
text(4330,150,'P','HorizontalAlignment','center')
text(4370,850,'QRS','HorizontalAlignment','center')
subplot(2,1,2)
plot(aFib)
title('Atrial Fibrillation')
xlim([4000,5200])
xlabel('Samples')
ylabel('Amplitude (mV)')

% 步骤2:数据预处理
% 基于步骤1对ECG信号长度的观察结果,应重新规整数据长度,使它们的长度都为9000个样本。该函数会忽略少于9000个样本的信号。如果信号的样本超过9000个,则将其分成尽可能多的包含9000个样本的信号段,并忽略剩余样本。
% 目标信号长度
targetLength = 9000;
signalsIn = Signals;
labelsIn = Labels;
signalsOut = {};
labelsOut = {};
Signals = {};
Labels = {};

for idx = 1:numel(signalsIn)
    x = signalsIn{idx};
    y = labelsIn(idx);

    % 确保x为列向量
    x = x(:);

    % 计算ECG数据中目标信号长度的样本块数量
    numSigs = floor(length(x)/targetLength);
    if numSigs == 0
        continue;
    end

    % 将信号截断为包含numSigs个目标信号长度targetLength的片段
    x = x(1:numSigs * targetLength);

    % 将x的尺寸重置为targetLength * numSigs的矩阵
    M = reshape(x,targetLength,numSigs);

    % 为矩阵M的每一列向量分配对应的numSigs个真实标签
    y = repmat(y,[numSigs,1]);

    % 将矩阵M沿垂直方向拼接成元胞数组
    signalsOut = [signalsOut; mat2cell(M.',ones(numSigs,1))];
    labelsOut = [labelsOut; cellstr(y)];
end

labelsOut = categorical(labelsOut);
Signals = signalsOut;
Labels = labelsOut;

% 步骤3：使用原始信号数据训练分类器
% 观察规整后的数据标签分布情况，结果可显示有718个AFib信号和4937个正常信号，比例为1:7
summary(Labels)

% 根据信号类别划分信号
afibX = Signals(Labels == 'A'); 
afibY = Labels(Labels == 'A'); 
normalX = Signals(Labels == 'N'); 
normalY = Labels(Labels == 'N'); 

% 使用 dividerand 将每个类的目标随机分为训练集和测试集
[trainIndA, ~, testIndA] = dividerand(718, 0.9, 0.0, 0.1); 
[trainIndN, ~, testIndN] = dividerand(4937, 0.9, 0.0, 0.1); 

XTrainA = afibX(trainIndA); 
YTrainA = afibY(trainIndA); 
XTrainN = normalX(trainIndN); 
YTrainN = normalY(trainIndN); 

XTestA = afibX(testIndA); 
YTestA = afibY(testIndA); 
XTestN = normalX(testIndN); 
YTestN = normalY(testIndN); 

% 过采样平衡分布（训练集：646 AFib→重复7次取634×7，4937正常→取前4438；测试集：72 AFib→重复7次取70×7，494正常→取前490）
XTrain = [repmat(XTrainA(1:634), 7, 1); XTrainN(1:4438)]; 
YTrain = [repmat(YTrainA(1:634), 7, 1); YTrainN(1:4438)]; 
XTest = [repmat(XTestA(1:70), 7, 1); XTestN(1:490)]; 
YTest = [repmat(YTestA(1:70), 7, 1); YTestN(1:490)]; 

% 检验过采样后的分布
summary(YTrain) 
summary(YTest) 

% 步骤4：定义 Bi-LSTM 网络架构
% 步骤4：定义 Bi-LSTM 网络架构
layers = [ ...
    sequenceInputLayer(1)             %!输入数据为1维数据
    bilstmLayer(100,'OutputMode','last') %!100个隐含单元,输出序列最后一个元素
    fullyConnectedLayer(2)             %!全连接层
    softmaxLayer                       %!softmax层  
    classificationLayer               %!交叉熵分类层
]

% Bi-LSTM超参数设置
options = trainingOptions('adam',...    %!ADAM求解器
    'MaxEpochs',10,...                 %!最大训练epoch次数
    'MiniBatchSize',100,...             %!小批量尺寸
    'InitialLearnRate',0.01,...         %!学习率
    'SequenceLength',1000,...           %!序列长度(分解信号为小片段)
    'GradientThreshold',1,...           %!梯度阈值(防爆炸)
    'ExecutionEnvironment','auto',...    %!自动选硬件(GPU优先)
    'plots','training-progress',...     %!绘制训练过程
    'Verbose',false);                   %!不显示命令行训练日志

% 步骤5：训练 Bi-LSTM 网络
% 训练设置好的 Bi-LSTM 网络，并把训练好的模型存储到对象 net
net = trainNetwork(XTrain, YTrain, layers, options);

% 步骤6：可视化训练和测试准确度
% 对训练数据进行分类
trainPred = classify(net, XTrain, 'SequenceLength', 1000);
%!计算训练准确度  （补全%!计(string=提取这4张图片中的代码)算训练准确度）
LSTMAccuracy = sum(trainPred == YTrain) / numel(YTrain) * 100;
% 使用 confusionchart 命令计算用于测试数据预测的总体训练分类准确度
%!将 'RowSummary' 指定为 'row-normalized' 以在行汇总中显示真正率和假正率  
%!此外，将 'ColumnSummary' 指定为 'column-normalized' 以在列汇总中显示正预测值和假发现率  

figure
confusionchart(YTrain, trainPred, 'ColumnSummary', 'column-normalized', ...
              'RowSummary', 'row-normalized', 'Title', 'Confusion Chart for LSTM');

%!对测试数据进行分类  （补全%!对(MISSING)）
testPred = classify(net, XTest, 'SequenceLength', 1000);
%!计算测试准确度  （补全%!计(MISSING)）
LSTMAccuracy = sum(testPred == YTest) / numel(YTest) * 100;
%!使用 confusionchart 命令计算用于测试数据预测的总体测试分类准确度  
%!将 'RowSummary' 指定为 'row-normalized' 以在行汇总中显示真正率和假正率  
%!此外，将 'ColumnSummary' 指定为 'column-normalized' 以在列汇总中显示正预测值和假发现率  

figure
confusionchart(YTest, testPred, 'ColumnSummary', 'column-normalized', ...
              'RowSummary', 'row-normalized', 'Title', 'Confusion Chart for LSTM');



% 步骤7：通过特征提取提高性能
%!根据步骤6的测试结果可知总体训练与测试准确度在50%到60%之间。故考虑  
%!从数据中提取特征来帮助分类器提升训练和测试准确度。为了决定提取哪些  
%!特征，本示例首先计算时频图像(如频谱图)  

fs = 300;  % 采样频率

%!可视化每个信号类型的频谱图  
figure
subplot(2,1,1);
pspectrum(normal, fs, 'spectrogram', 'TimeResolution', 0.5)
title('Normal Signal')
subplot(2,1,2);
pspectrum(aFib, fs, 'spectrogram', 'TimeResolution', 0.5)
title('AFib Signal')

%!然后通过图像特征提取，将图像转换为一维特征，再训练Bi-LSTM网络  
%!首先使用时频矩中的瞬时频率提取频谱图信息  
[instFreqA, tA] = instfreq(aFib, fs);
[instFreqN, tN] = instfreq(normal, fs);

%!可视化每个信号类型的瞬时频率（短时傅里叶变换计算）
figure
subplot(2,1,1);
plot(tN, instFreqN)
title('Normal Signal')
xlabel('Time(s)')
ylabel('Instantaneous Frequency')
subplot(2,1,2);
plot(tA, instFreqA)
title('AFib Signal')
xlabel('Time(s)')
ylabel('Instantaneous Frequency')

%!使用cellfun将instfreq函数应用于训练集和测试集 
instfreqTrain = cellfun(@(x) instfreq(x, fs)', XTrain, 'UniformOutput', false);
instfreqTest = cellfun(@(x) instfreq(x, fs)', XTest, 'UniformOutput', false);  % 修正原图笔误：去掉多余引号

%!然后使用时频矩中的谱熵提取频谱图信息（测量频谱尖度/平坦度）  
% 尖峰频谱（如正弦波）→低谱熵；平坦频谱（如白噪声）→高谱熵
[pentropyA, tA2] = pentropy(aFib, fs);
[pentropyN, tN2] = pentropy(normal, fs);

% 可视化每个信号类型的谱熵
figure
subplot(2,1,1)
plot(tN2, pentropyN)
title('Normal Signal')
ylabel('Spectral Entropy')
subplot(2,1,2)
plot(tA2, pentropyA)
title('AFib Signal')
xlabel('Time (s)')
ylabel('Spectral Entropy')

%!使用cellfun将pentropy函数应用于训练集和测试集  
pentropyTrain = cellfun(@(x) pentropy(x, fs)', XTrain, 'UniformOutput', false);
pentropyTest = cellfun(@(x) pentropy(x, fs)', XTest, 'UniformOutput', false);

%!串联瞬时频率与谱熵两种特征（新数据每个单元含2维特征）  
XTrain2 = cellfun(@(x,y) [x; y], instfreqTrain, pentropyTrain, 'UniformOutput', false);
XTest2 = cellfun(@(x,y) [x; y], instfreqTest, pentropyTest, 'UniformOutput', false);

% 步骤8：标准化数据
%!由于提取特征的数据量级差异大，需用训练集均值和标准差标准化  
% 计算训练集特征均值和标准差（展平所有单元）
mean(instFreqN)
mean(pentropyN)
XV = [XTrain2{:}]%cell2mat(cellfun(@(x) x(:), XTrain2, 'UniformOutput', false));  % 修正原图笔误：XV = [XTrain2(:)] → 正确展平方式
mu = mean(XV, 2);  % 按行求均值（每个特征的均值）
sg = std(XV, [], 2);  % 按行求标准差（每个特征的标准差）

% 标准化训练集
XTrainSD = cellfun(@(x) (x - mu) ./ sg, XTrain2, 'UniformOutput', false);
% 标准化测试集（用训练集的mu和sg）
XTestSD = cellfun(@(x) (x - mu) ./ sg, XTest2, 'UniformOutput', false);

%!显示标准化后瞬时频率和谱熵的均值（应接近0）  
instFreqNSD = XTrainSD{1}(1,:);  % 第一个单元的瞬时频率（标准化后）
pentropyNSD = XTrainSD{1}(2,:);  % 第一个单元的谱熵（标准化后）
mean(instFreqNSD)
mean(pentropyNSD)

% 步骤9：修改Bi-LSTM网络架构（适应2维特征）
%!根据步骤8提取的特征含2维，需修改输入层  
layers = [
    sequenceInputLayer(2)                  %!输入数据为二维数据  
    bilstmLayer(100, 'OutputMode', 'last')
    fullyConnectedLayer(2)
    softmaxLayer
    classificationLayer
];

% 调整训练选项（增加epoch数提升性能）
options = trainingOptions('adam', ...
    'MaxEpochs', 30, ...                   %!将最大epoch数设置为30  
    'MiniBatchSize', 100, ...           
    'InitialLearnRate', 0.01, ...       
    'GradientThreshold', 1, ...       
    'ExecutionEnvironment', "auto", ...
    'plots', 'training-progress', ...
    'Verbose', false);

% 步骤10：用时频特征训练LSTM网络
%!使用提取特征后的数据训练修改后的Bi-LSTM网络，存储到net2 
net2 = trainNetwork(XTrainSD, YTrain, layers, options);

% 步骤11：可视化训练和测试准确度（混淆矩阵）
%!用更新后的网络对训练数据分类，可视化为混淆矩阵  
trainPred2 = classify(net2, XTrainSD);
LSTMAccuracy = sum(trainPred2 == YTrain) / numel(YTrain) * 100;
figure
confusionchart(YTrain, trainPred2, 'ColumnSummary', 'column-normalized', ...
    'RowSummary', 'row-normalized', 'Title', 'Confusion Chart for LSTM');

%!用更新后的网络对测试数据分类，绘制混淆矩阵检查准确度  
testPred2 = classify(net2, XTestSD);
LSTMAccuracy = sum(testPred2 == YTest) / numel(YTest) * 100;
figure
confusionchart(YTest, testPred2, 'ColumnSummary', 'column-normalized', ...
    'RowSummary', 'row-normalized', 'Title', 'Confusion Chart for LSTM');