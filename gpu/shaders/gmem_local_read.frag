#version 450

layout(input_attachment_index = 0, set = 0, binding = 0) uniform subpassInput inColor;
layout(location = 0) out vec4 outColor;

void main() {
    vec4 v = subpassLoad(inColor);
    outColor = v + vec4(1.0, 0.5, 0.25, 0.125);
}
