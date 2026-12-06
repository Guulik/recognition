import CoreML
import PhotosUI
import SwiftUI
import UIKit
import Vision

@main
struct RecognitionApp: App {
    var body: some Scene {
        WindowGroup { RecognitionView() }
    }
}

struct RecognitionView: View {
    @State private var pickedPhoto: PhotosPickerItem?
    @State private var preview: UIImage?
    @State private var labels: [String] = []
    @State private var status = "Выберите фотографию."

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    PhotosPicker("Выбрать фото", selection: $pickedPhoto, matching: .images)
                    if let preview {
                        Image(uiImage: preview).resizable().scaledToFit().frame(maxHeight: 300)
                    }
                    Text(status)
                    ForEach(labels.indices, id: \.self) { index in
                        Text(labels[index])
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding()
            }
            .navigationTitle("Распознавание")
        }
        .task(id: pickedPhoto) {
            guard let pickedPhoto else { return }
            labels = []
            preview = nil
            status = "Распознавание…"
            do {
                guard let data = try await pickedPhoto.loadTransferable(type: Data.self),
                      let image = UIImage(data: data) else {
                    throw ClassifierError.unreadableImage
                }
                try Task.checkCancellation()
                preview = image
                let result = try await Task.detached(priority: .userInitiated) {
                    try classify(data: data)
                }.value
                try Task.checkCancellation()
                labels = result
                status = "Предсказанные классы"
            } catch {
                if !Task.isCancelled { status = error.localizedDescription }
            }
        }
    }
}

enum ClassifierError: LocalizedError {
    case unreadableImage, missingModel

    var errorDescription: String? {
        switch self {
        case .unreadableImage: return "Не удалось прочитать изображение."
        case .missingModel: return "Добавьте MobileNetV2.mlmodel в проект."
        }
    }
}

func classify(data: Data) throws -> [String] {
    guard let url = Bundle.main.url(forResource: "MobileNetV2", withExtension: "mlmodelc") else {
        throw ClassifierError.missingModel
    }
    let model = try VNCoreMLModel(for: MLModel(contentsOf: url))
    let request = VNCoreMLRequest(model: model)
    request.imageCropAndScaleOption = .centerCrop
    try VNImageRequestHandler(data: data, options: [:]).perform([request])
    return (request.results as? [VNClassificationObservation] ?? []).prefix(5).map {
        "\($0.identifier) — \(Int(($0.confidence * 100).rounded())) %"
    }
}
